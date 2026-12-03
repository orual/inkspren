"""DeepSeek-V3.2-style Lightning Indexer for Inkling 2 Mini's 8 NoPE full-attention visits.

Architecture (per full-attention visit v in 0..8):
  q_I = (h_in @ W_Q).view(L, H_I, d_I)      # [L, H_I, d_I]
  k_I = LayerNorm(h_in @ W_K)               # [L, d_I]  (MQA: single shared key head)
  w_I = h_in @ W_w                          # [L, H_I]
  I[t, s] = sum_{j=0}^{H_I-1} w_I[t, j] * ReLU(q_I[t, j] . k_I[s])

Runtime footprint on Inkling 2 Mini (E=2304, 8 full visits, H_I=4, d_I=64):
  - Total params: ~5.97M (~12 MB BF16 / ~6 MB Q8)
  - Int8 key cache: 8 * (64 + 2) = 528 B/token -> 155 MiB @ 307k, 258 MiB @ 512k
  - Scan time @ 640 GB/s (RX 9070 XT): ~0.24 ms across all 8 layers
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

INKLING_HIDDEN_SIZE = 2304
INKLING_FULL_VISITS = 8
# Execution slots of the 8 NoPE full-attention visits in Inkling 2 Mini
# (physical layers [5, 11, 17, 23] across 3 loop passes over 6..18).
INKLING_FULL_SLOTS = (5, 11, 17, 29, 35, 41, 47, 23)


@dataclass
class IndexerConfig:
    hidden_size: int = INKLING_HIDDEN_SIZE
    num_visits: int = INKLING_FULL_VISITS
    num_heads: int = 4
    head_dim: int = 64
    page_rows: int = 128


def _ste_int8_per_token(x: torch.Tensor) -> torch.Tensor:
    """Symmetric per-token int8 fake quantization with straight-through estimator."""
    max_abs = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
    scale = max_abs / 127.0
    q = torch.clamp(torch.round(x / scale), -127.0, 127.0) * scale
    return x + (q - x).detach()


class VisitLightningIndexer(nn.Module):
    def __init__(self, cfg: IndexerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.wq = nn.Linear(cfg.hidden_size, cfg.num_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.hidden_size, cfg.head_dim, bias=False)
        self.k_norm = nn.LayerNorm(cfg.head_dim)
        self.w_head = nn.Linear(cfg.hidden_size, cfg.num_heads, bias=False)
        # Small init on w_head keeps initial logits well-scaled for KL stability.
        nn.init.normal_(self.w_head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        h_all: torch.Tensor,
        query_idx: torch.Tensor,
        *,
        h_q: torch.Tensor | None = None,
        quantize: bool = False,
        leaky_slope: float = 0.0,
    ) -> torch.Tensor:
        """Compute indexer logits for sampled query positions against all keys.

        Args:
            h_all: [L, E] pre-attention key hidden states (`xin[1]`) for one full-attention visit.
            query_idx: [M] int64 positions t in [0, L).
            h_q: optional [M, E] pre-attention query hidden states (`xin[0]`); defaults to h_all[query_idx].
            quantize: apply symmetric per-token int8 STE fake-quantization to q_I and k_I.
            leaky_slope: optional negative slope for LeakyReLU during warmup to prevent dead-ReLU collapse.

        Returns:
            logits: [M, L] float32 causal indexer scores (-inf for s > t).
        """
        L = h_all.shape[0]
        if h_q is None:
            h_q = h_all.index_select(0, query_idx)  # [M, E]

        q = self.wq(h_q).view(-1, self.cfg.num_heads, self.cfg.head_dim)  # [M, H_I, d_I]
        k = self.k_norm(self.wk(h_all))  # [L, d_I]
        w = self.w_head(h_q)  # [M, H_I]

        if quantize:
            q = _ste_int8_per_token(q)
            k = _ste_int8_per_token(k)

        scale = self.cfg.head_dim ** -0.5
        # [M, H_I, L]
        dots = torch.einsum("mhd,ld->mhl", q.float(), k.float()) * scale
        act = F.leaky_relu(dots, negative_slope=leaky_slope) if leaky_slope > 0.0 else F.relu(dots)
        scores = torch.einsum("mh,mhl->ml", w.float(), act)

        # Causal mask: s <= query_idx[m]
        key_pos = torch.arange(L, device=h_all.device).unsqueeze(0)  # [1, L]
        causal = key_pos <= query_idx.unsqueeze(1)  # [M, L]
        return scores.masked_fill(~causal, float("-inf"))


class InklingLightningIndexer(nn.Module):
    def __init__(self, cfg: IndexerConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or IndexerConfig()
        self.visits = nn.ModuleList(
            [VisitLightningIndexer(self.cfg) for _ in range(self.cfg.num_visits)]
        )

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_visit(
        self,
        visit_idx: int,
        h_all: torch.Tensor,
        query_idx: torch.Tensor,
        *,
        h_q: torch.Tensor | None = None,
        quantize: bool = False,
        leaky_slope: float = 0.0,
    ) -> torch.Tensor:
        return self.visits[visit_idx](
            h_all, query_idx, h_q=h_q, quantize=quantize, leaky_slope=leaky_slope
        )

    def export_state_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for v, mod in enumerate(self.visits):
            out[f"visit.{v}.wq.weight"] = mod.wq.weight.detach().to(torch.bfloat16).cpu()
            out[f"visit.{v}.wk.weight"] = mod.wk.weight.detach().to(torch.bfloat16).cpu()
            out[f"visit.{v}.k_norm.weight"] = mod.k_norm.weight.detach().to(torch.float32).cpu()
            out[f"visit.{v}.k_norm.bias"] = mod.k_norm.bias.detach().to(torch.float32).cpu()
            out[f"visit.{v}.w_head.weight"] = mod.w_head.weight.detach().to(torch.bfloat16).cpu()
        return out

    def save_safetensors(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        metadata = {
            "hidden_size": str(self.cfg.hidden_size),
            "num_visits": str(self.cfg.num_visits),
            "num_heads": str(self.cfg.num_heads),
            "head_dim": str(self.cfg.head_dim),
            "full_slots": ",".join(map(str, INKLING_FULL_SLOTS)),
        }
        save_file(self.export_state_dict(), str(path), metadata=metadata)


@torch.no_grad()
def compute_recall_metrics(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    *,
    page_rows: int = 128,
    token_ks: tuple[int, ...] = (512, 2048),
    page_ks: tuple[int, ...] = (24, 64),
) -> Dict[str, float]:
    """Measure fraction of teacher softmax mass captured by student's top-K tokens & pages.

    Args:
        student_logits: [M, L] causal logits from Lightning Indexer.
        teacher_probs: [M, L] exact dense attention probability distribution (sums to 1 along L).
    """
    M, L = student_logits.shape
    metrics: Dict[str, float] = {}

    for k in token_ks:
        kk = min(k, L)
        top_idx = student_logits.topk(kk, dim=-1).indices  # [M, kk]
        captured = teacher_probs.gather(-1, top_idx).sum(dim=-1).mean().item()
        metrics[f"recall_tok@{k}"] = captured

    n_pages = L // page_rows
    if n_pages > 0:
        L_trim = n_pages * page_rows
        s_pages = student_logits[:, :L_trim].view(M, n_pages, page_rows).amax(dim=-1)
        t_pages = teacher_probs[:, :L_trim].view(M, n_pages, page_rows).sum(dim=-1)
        t_total = t_pages.sum(dim=-1).clamp(min=1e-8)
        for pk in page_ks:
            kk = min(pk, n_pages)
            top_p = s_pages.topk(kk, dim=-1).indices
            captured_p = (t_pages.gather(-1, top_p).sum(dim=-1) / t_total).mean().item()
            metrics[f"recall_page@{pk}"] = captured_p

    return metrics

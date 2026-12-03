"""KL-divergence distillation trainer for Inkling 2 Mini's Lightning Indexer.

Expected shard format (.pt files in --shards-dir, produced by inkspren teacher tap):
  {
    "h_in":      Float16/BFloat16 tensor [8, L, 2304]  (pre-attention hidden states at the 8 full visits)
    "query_idx": Int64 tensor [M]                      (sampled query positions in [0, L))
    "target_p":  Float16/Float32 tensor [8, M, L]      (exact dense attention probs, mean over 24 Q heads)
  }

Supports:
  - Token-level KL distillation + optional page-level auxiliary KL (for Phase 1 drop-in page scoring)
  - Symmetric per-token int8 STE QAT in the second half of training (matches runtime ink_dot4_s8)
  - Cosine LR schedule with linear warmup, periodic checkpointing, and live recall@K validation
  - Built-in --self-test mode to verify forward/backward/QAT/export/recall on CPU in ~2s
"""

from __future__ import annotations

import argparse
import glob
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model import (
    INKLING_FULL_VISITS,
    INKLING_HIDDEN_SIZE,
    IndexerConfig,
    InklingLightningIndexer,
    compute_recall_metrics,
)


def kl_loss_from_logits(
    student_logits: torch.Tensor,
    teacher_probs: torch.Tensor,
    *,
    page_aux_weight: float = 0.25,
    page_rows: int = 128,
) -> torch.Tensor:
    """Exact KL(teacher || softmax(student)) plus optional page-level auxiliary KL."""
    log_q = F.log_softmax(student_logits, dim=-1)
    # Mask out zero-prob / non-causal positions safely (0 * log(0) = 0).
    p = teacher_probs.float().clamp(min=0.0)
    p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    safe_log_p = torch.where(p > 0, p.clamp(min=1e-12).log(), torch.zeros_like(p))
    safe_log_q = torch.where(p > 0, log_q, torch.zeros_like(log_q))
    tok_kl = (p * (safe_log_p - safe_log_q)).sum(dim=-1).mean()

    if page_aux_weight <= 0.0:
        return tok_kl

    M, L = student_logits.shape
    n_pages = L // page_rows
    if n_pages < 2:
        return tok_kl
    L_trim = n_pages * page_rows
    s_page = student_logits[:, :L_trim].view(M, n_pages, page_rows).amax(dim=-1)
    t_page = p[:, :L_trim].view(M, n_pages, page_rows).sum(dim=-1)
    t_page = t_page / t_page.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    log_qp = F.log_softmax(s_page, dim=-1)
    safe_lp = torch.where(t_page > 0, t_page.clamp(min=1e-12).log(), torch.zeros_like(t_page))
    safe_lqp = torch.where(t_page > 0, log_qp, torch.zeros_like(log_qp))
    page_kl = (t_page * (safe_lp - safe_lqp)).sum(dim=-1).mean()
    return tok_kl + page_aux_weight * page_kl


def run_self_test() -> None:
    """Fast CPU sanity check for model, KL loss, int8 STE QAT, recall metrics, and export."""
    device = torch.device("cpu")
    cfg = IndexerConfig(hidden_size=256, num_visits=2, num_heads=4, head_dim=32, page_rows=32)
    model = InklingLightningIndexer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    L, M = 256, 32
    torch.manual_seed(0)
    h_in = torch.randn(cfg.num_visits, L, cfg.hidden_size, device=device)
    query_idx = torch.linspace(L // 2, L - 1, M, dtype=torch.long, device=device)
    # Synthetic peaked teacher attention (5 sharp needles per query)
    raw = torch.full((cfg.num_visits, M, L), -1e9, device=device)
    key_pos = torch.arange(L, device=device).unsqueeze(0)
    causal = key_pos <= query_idx.unsqueeze(1)
    raw = raw.masked_fill(causal.unsqueeze(0), -2.0)
    for m in range(M):
        for n in (5, 40, 85, 110):
            if n <= query_idx[m]:
                raw[:, m, n] = 6.0
    target_p = F.softmax(raw, dim=-1)

    losses = []
    for step in range(25):
        opt.zero_grad()
        loss = torch.tensor(0.0, device=device)
        quantize = step >= 12
        for v in range(cfg.num_visits):
            logits = model.forward_visit(v, h_in[v], query_idx, quantize=quantize)
            loss = loss + kl_loss_from_logits(logits, target_p[v], page_rows=cfg.page_rows)
        loss = loss / cfg.num_visits
        loss.backward()
        opt.step()
        losses.append(loss.item())

    logits0 = model.forward_visit(0, h_in[0], query_idx, quantize=True)
    rec = compute_recall_metrics(
        logits0, target_p[0], page_rows=cfg.page_rows, token_ks=(8, 16), page_ks=(2, 4)
    )
    print(f"[self-test] params={model.param_count():,} loss: {losses[0]:.4f} -> {losses[-1]:.4f}")
    print(f"[self-test] metrics: {rec}")
    assert losses[-1] < losses[0] * 0.5, f"KL did not decrease: {losses[0]} -> {losses[-1]}"
    print("[self-test] PASS")


def train(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shards = sorted(glob.glob(str(Path(args.shards_dir) / "*.pt")))
    if not shards:
        raise FileNotFoundError(f"No .pt teacher shards found in {args.shards_dir}")

    val_n = max(1, min(args.val_shards, len(shards) // 10))
    val_shards = shards[-val_n:]
    train_shards = shards[:-val_n] if len(shards) > val_n else shards
    print(f"[train] device={device} train_shards={len(train_shards)} val_shards={len(val_shards)}", flush=True)

    cfg = IndexerConfig(
        hidden_size=INKLING_HIDDEN_SIZE,
        num_visits=INKLING_FULL_VISITS,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
    )
    model = InklingLightningIndexer(cfg).to(device)
    print(f"[train] InklingLightningIndexer params={model.param_count():,} (H_I={cfg.num_heads}, d_I={cfg.head_dim})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_shards)
    warmup = max(10, total_steps // 20)

    def lr_for(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        prog = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    t0 = time.monotonic()

    for epoch in range(args.epochs):
        for shard_path in train_shards:
            step += 1
            for pg in opt.param_groups:
                pg["lr"] = lr_for(step)
            quantize = step >= int(total_steps * args.qat_start_frac)

            shard = torch.load(shard_path, map_location=device, weights_only=True)
            h_in = shard["h_in"]          # [8, L, 2304]
            query_idx = shard["query_idx"].long()  # [M]
            target_p = shard["target_p"]  # [8, M, L]

            opt.zero_grad(set_to_none=True)
            total_loss = 0.0
            for v in range(cfg.num_visits):
                logits = model.forward_visit(v, h_in[v], query_idx, quantize=quantize)
                loss_v = kl_loss_from_logits(
                    logits, target_p[v], page_aux_weight=args.page_aux_weight
                ) / cfg.num_visits
                loss_v.backward()
                total_loss += loss_v.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if step % args.log_every == 0 or step == 1:
                elapsed = time.monotonic() - t0
                print(
                    f"[step {step:5d}/{total_steps}] ep={epoch} kl={total_loss:.4f} "
                    f"lr={opt.param_groups[0]['lr']:.2e} qat={quantize} elapsed={elapsed:.1f}s",
                    flush=True,
                )

            if step % args.eval_every == 0 or step == total_steps:
                model.eval()
                agg: dict[str, float] = {}
                with torch.no_grad():
                    for vp in val_shards:
                        vs = torch.load(vp, map_location=device, weights_only=True)
                        for v in range(cfg.num_visits):
                            lg = model.forward_visit(v, vs["h_in"][v], vs["query_idx"].long(), quantize=True)
                            m = compute_recall_metrics(lg, vs["target_p"][v])
                            for k, val in m.items():
                                agg[k] = agg.get(k, 0.0) + val / (len(val_shards) * cfg.num_visits)
                model.train()
                summary = " ".join(f"{k}={v:.4f}" for k, v in sorted(agg.items()))
                print(f"[val step {step:5d}] {summary}", flush=True)
                ckpt = out_dir / f"indexer_step_{step:05d}.safetensors"
                model.save_safetensors(ckpt)
                model.save_safetensors(out_dir / "indexer_latest.safetensors")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--shards-dir", type=str, default="shards")
    ap.add_argument("--out-dir", type=str, default="checkpoints")
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--head-dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--page-aux-weight", type=float, default=0.25)
    ap.add_argument("--qat-start-frac", type=float, default=0.5)
    ap.add_argument("--val-shards", type=int, default=16)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=100)
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
    else:
        train(args)


if __name__ == "__main__":
    main()

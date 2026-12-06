#!/usr/bin/env python3
"""Stage 2 GPU-0 joint trainer: Layer-23 Backbone LoRA (`layers.23.wo`) + Tier-A Readout.

Holds Inkling's complete Layer-23 frozen weights (all 128 MoE experts + router +
convs + norms = ~1.95 GiB FP16) AND full `lm_head` (~0.86 GiB FP16) permanently
resident in GPU-0 VRAM (~2.81 GiB total on RX 6800/6900 XT, 16 GiB).

Differentiates jointly through:
  1. `layers.23.wo.lora_{a,b}` (pass 0, rank <= 64, exact F16 STE)
  2. Channel-local 4-tap post-attention conv (`blk.23.attn_post_conv`)
  3. Resident FP16 top-8 routed MoE FFN (`blk.23.ffn_*_exps`) + post-FFN conv
  4. Final depth-attention mix (`attn_res_output_query`) + `output_norm`
  5. Full Tier-A `ImsaReadoutModule` (`output_channel_embedding`, rank-128 SiLU
     `output_channel_head`, `{silence,tool,peer}` unembed adapters)
  6. Resident FP16 `lm_head` + `softcap=30.0` full-vocabulary cross-entropy

Exports a single unified native `IMSA0001` `.imsa` archive containing BOTH the
f16 `[3, rank, in]` / `[3, out, rank]` backbone LoRA tensors and the f32 readout
tensors, self-verified with `export.parse_adapter()`.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from export import (
    CHANNELS,
    DEFAULT_EOM_ID,
    DEFAULT_LORA_ALPHA,
    DEFAULT_PEER_ID,
    DEFAULT_SILENCE_ID,
    DEFAULT_TOOL_ID,
    E,
    LORA_PASSES,
    MAGIC,
    parse_adapter,
)
from precision import round_half
from rows import conv4
from suffix import depth, rms
from thermal_guard import ThermalGuard
from train_imsa_gpu import (
    DEFAULT_IQ3_GGUF,
    ImsaReadoutModule,
    load_lm_head_fp16,
    make_orthogonal_channel_embedding,
    weighted_ce_loss,
)
from weights import Weights

DEFAULT_GGML_LIB = Path(
    "/home/orual/.cache/erisinky/llama.cpp-8a97fa98ab1a454709bbf5ac979661feaeadec40/build/bin/libggml-cpu.so"
)
DEFAULT_GGML_SHA256 = "664a3802f5d6b2ba96eee311e380089c01dcc901696831dbf49c5957a88f7b9e"

N_EXPERTS = 128
TOP_K = 8
WO_IN = 3072


class ResidentLayer23(nn.Module):
    """Frozen Layer-23 MoE + conv + final depth-mix permanently resident on GPU 0 (~1.95 GiB)."""

    def __init__(
        self,
        gguf_path: Path,
        device: torch.device,
        ggml_lib: Path = DEFAULT_GGML_LIB,
        ggml_sha256: str = DEFAULT_GGML_SHA256,
    ) -> None:
        super().__init__()
        t0 = time.monotonic()
        w = Weights(gguf_path, ggml_library=ggml_lib, ggml_sha256=ggml_sha256)

        def _f32(name: str) -> torch.Tensor:
            return torch.from_numpy(w.tensor(name).copy()).to(device=device, dtype=torch.float32)

        def _f16(name: str) -> torch.Tensor:
            return torch.from_numpy(w.tensor(name).copy()).to(device=device, dtype=torch.float16)

        self.register_buffer("attn_post_conv", _f32("blk.23.attn_post_conv.weight"))
        self.register_buffer("ffn_res_query", _f32("blk.23.ffn_res_query.weight"))
        self.register_buffer("ffn_norm", _f32("blk.23.ffn_norm.weight"))
        self.register_buffer("ffn_gate_inp", _f32("blk.23.ffn_gate_inp.weight"))
        self.register_buffer("exp_probs_b", _f32("blk.23.exp_probs_b.bias"))
        self.register_buffer("ffn_post_conv", _f32("blk.23.ffn_post_conv.weight"))
        self.register_buffer("output_res_query", _f32("output_res_query.weight"))
        self.register_buffer("output_norm", _f32("output_norm.weight"))

        # Load all 128 experts into contiguous FP16 tensors on GPU 0.
        gu = torch.empty((N_EXPERTS, 2304, 2304), dtype=torch.float16, device=device)
        dn = torch.empty((N_EXPERTS, 2304, 1152), dtype=torch.float16, device=device)
        for e in range(N_EXPERTS):
            gu[e].copy_(
                torch.from_numpy(w.tensor("blk.23.ffn_gate_up_exps.weight", e).copy()).to(
                    device=device, dtype=torch.float16, non_blocking=True
                )
            )
            dn[e].copy_(
                torch.from_numpy(w.tensor("blk.23.ffn_down_exps.weight", e).copy()).to(
                    device=device, dtype=torch.float16, non_blocking=True
                )
            )
        w.close()
        self.register_buffer("ffn_gate_up_exps", gu)
        self.register_buffer("ffn_down_exps", dn)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        mb = sum(b.numel() * b.element_size() for b in self.buffers()) / (1024**2)
        print(
            f"[model] resident Layer-23 FP16 ({mb:.1f} MiB, 128 experts) on {device} in {time.monotonic() - t0:.2f}s",
            flush=True,
        )

    def routed_ffn(self, x: torch.Tensor) -> torch.Tensor:
        # Exact top-8 sigmoid routing matching suffix.py::routed_ffn (layer 23 >= 20 -> unscaled).
        scores = F.linear(x, self.ffn_gate_inp).sigmoid()
        order = (scores + self.exp_probs_b).argsort(dim=-1, descending=True, stable=True)[:, :TOP_K]
        selected = scores.gather(1, order)
        coeff = 8.0 * selected / (selected.sum(dim=-1, keepdim=True) + 1e-20)

        out = torch.zeros_like(x)
        x_h = x.half()
        for expert in order.detach().unique(sorted=True).tolist():
            row_idx, k_slot = (order == expert).nonzero(as_tuple=True)
            gu = F.linear(x_h[row_idx], self.ffn_gate_up_exps[expert]).float()
            g, u = gu.chunk(2, dim=-1)
            act = 4.0 * (g / 4.0).tanh() * g.sigmoid() * (25.0 * (u / 25.0).tanh())
            v = F.linear(act.half(), self.ffn_down_exps[expert]).float()
            out.index_add_(0, row_idx, v * coeff[row_idx, k_slot, None])
        return out

    def forward_from_wo(
        self,
        raw_wo: torch.Tensor,
        attention_residual: torch.Tensor,
        bank: list[torch.Tensor],
        prev: torch.Tensor,
    ) -> torch.Tensor:
        inv_s5 = 1.0 / math.sqrt(5.0)
        mid = attention_residual + (raw_wo + conv4(raw_wo, self.attn_post_conv, prev)) * inv_s5
        (u,) = depth((*bank, mid), self.ffn_res_query)
        x = rms(u, self.ffn_norm)
        if x.requires_grad and x.shape[0] > 2048:
            from torch.utils.checkpoint import checkpoint as _ckpt
            chunks = [
                _ckpt(self.routed_ffn, x[i : i + 2048], use_reentrant=False)
                for i in range(0, x.shape[0], 2048)
            ]
            raw_ffn = torch.cat(chunks, dim=0)
        else:
            raw_ffn = self.routed_ffn(x)
        cur = mid + (raw_ffn + conv4(raw_ffn, self.ffn_post_conv, prev)) * inv_s5
        (final_u,) = depth((*bank, cur), self.output_res_query)
        return rms(final_u, self.output_norm)


class PassLora(nn.Module):
    """Single-pass LoRA with exact F16 straight-through rounding matching `k_ms_lora_{a,b}`."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.a = nn.Parameter(
            torch.empty(rank, in_dim, dtype=torch.float32).uniform_(
                -1.0 / math.sqrt(in_dim), 1.0 / math.sqrt(in_dim)
            )
        )
        self.b = nn.Parameter(torch.zeros(out_dim, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            F.linear(round_half(x), round_half(self.a)) * (self.alpha / self.rank),
            round_half(self.b),
        )


def export_unified_imsa(
    readout: ImsaReadoutModule,
    wo_lora: PassLora,
    out_path: Path,
    *,
    layer: int = 23,
    pass_index: int = 0,
    native_framing: bool = True,
    channel_embedding: np.ndarray | None = None,
    channels_layout: list[dict] | None = None,
) -> None:
    """Export unified native `IMSA0001` archive with BOTH backbone LoRA (f16) and readout (f32)."""
    entries: list[tuple[str, str, np.ndarray]] = []
    if channel_embedding is not None:
        entries.append(("channel_embedding.weight", "f32", channel_embedding.astype("<f4")))
    entries.append(
        ("output_channel_embedding.weight", "f32", readout.output_channel_embedding.detach().cpu().numpy().astype("<f4"))
    )
    if readout.head_rank > 0:
        entries.append(("output_channel_head.w1", "f32", readout.head_w1.detach().cpu().numpy().astype("<f4")))
        entries.append(("output_channel_head.b1", "f32", readout.head_b1.detach().cpu().numpy().astype("<f4")))
        entries.append(("output_channel_head.w2", "f32", readout.head_w2.detach().cpu().numpy().astype("<f4")))
    entries.extend(
        [
            ("silence_adapter.unembed_delta", "f32", readout.silence_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("silence_adapter.unembed_bias", "f32", readout.silence_unembed_bias.detach().cpu().numpy().astype("<f4")),
            ("tool_adapter.unembed_delta", "f32", readout.tool_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("tool_adapter.unembed_bias", "f32", readout.tool_unembed_bias.detach().cpu().numpy().astype("<f4")),
            ("peer_adapter.unembed_delta", "f32", readout.peer_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("peer_adapter.unembed_bias", "f32", readout.peer_unembed_bias.detach().cpu().numpy().astype("<f4")),
        ]
    )

    # Pack pass-specific f16 [3, rank, in] and [3, out, rank] LoRA tensors.
    a_full = np.zeros((LORA_PASSES, wo_lora.rank, wo_lora.in_dim), dtype="<f2")
    b_full = np.zeros((LORA_PASSES, wo_lora.out_dim, wo_lora.rank), dtype="<f2")
    a_full[pass_index] = wo_lora.a.detach().cpu().numpy().astype("<f2")
    b_full[pass_index] = wo_lora.b.detach().cpu().numpy().astype("<f2")
    entries.append((f"layers.{layer}.wo.lora_a", "f16", a_full))
    entries.append((f"layers.{layer}.wo.lora_b", "f16", b_full))

    payload = bytearray()
    directory: list[dict] = []
    for name, dtype, arr in entries:
        arr = np.ascontiguousarray(arr)
        pad = (-len(payload)) % 16
        if pad:
            payload.extend(b"\x00" * pad)
        off = len(payload)
        raw = arr.tobytes()
        payload.extend(raw)
        directory.append(
            {
                "name": name,
                "dtype": dtype,
                "shape": list(arr.shape),
                "offset": off,
                "nbytes": len(raw),
            }
        )

    header = {
        "silence_token_id": DEFAULT_SILENCE_ID,
        "tool_token_id": DEFAULT_TOOL_ID,
        "peer_token_id": DEFAULT_PEER_ID,
        "end_message_token_id": DEFAULT_EOM_ID,
        "native_framing": native_framing,
        "preamble": "",
        "lora_rank": wo_lora.rank,
        "lora_alpha": float(wo_lora.alpha),
        "out_head_rank": readout.head_rank,
        "tensors": directory,
    }
    if channels_layout is not None:
        header["channels"] = channels_layout
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + bytes(payload)
    parse_adapter(blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(
        f"[export] wrote unified IMSA0001 (layers.{layer}.wo rank={wo_lora.rank} + head_rank={readout.head_rank}, "
        f"{len(blob) / 1024**2:.2f} MiB) -> {out_path}",
        flush=True,
    )


def run_smoke_test(model_path: Path, device_str: str, out_path: Path) -> None:
    """Verify ResidentLayer23 + PassLora + ImsaReadoutModule + unified IMSA0001 export on GPU 0."""
    device = torch.device(device_str)
    thermal = ThermalGuard(card="card1")
    print(
        f"[smoke] testing Stage 2 Coda LoRA + Readout on {device} ({torch.cuda.get_device_name(device)}) | {thermal.status_str()}",
        flush=True,
    )
    layer23 = ResidentLayer23(model_path, device)
    lm_head = load_lm_head_fp16(model_path, device)
    wo_lora = PassLora(WO_IN, E, rank=32, alpha=64.0).to(device)
    readout = ImsaReadoutModule(head_rank=128).to(device)

    n_rows = 32
    torch.manual_seed(0)
    input_wo = torch.randn(n_rows, WO_IN, device=device) * 0.2
    raw_wo = torch.randn(n_rows, E, device=device) * 0.2
    attn_res = torch.randn(n_rows, E, device=device) * 0.2
    bank = [torch.randn(n_rows, E, device=device) * 0.2 for _ in range(3)]
    prev = torch.full((n_rows, 3), n_rows, dtype=torch.long, device=device)
    channels = torch.tensor([3 + (i % 4) for i in range(n_rows)], dtype=torch.long, device=device)
    slots = channels - 3
    targets = torch.tensor([DEFAULT_SILENCE_ID if i % 3 == 0 else 1000 + i for i in range(n_rows)], dtype=torch.long, device=device)

    opt = torch.optim.AdamW(list(wo_lora.parameters()) + list(readout.parameters()), lr=1e-3)
    for step in range(1, 4):
        t0 = time.monotonic()
        opt.zero_grad(set_to_none=True)
        h = layer23.forward_from_wo(raw_wo + wo_lora(input_wo), attn_res, bank, prev)
        logits = readout.forward_logits(h, channels, slots, lm_head)
        loss = weighted_ce_loss(logits, targets, silence_weight=0.5)
        loss.backward()
        opt.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dt = time.monotonic() - t0
        a_norm = float(wo_lora.a.grad.norm().item()) if wo_lora.a.grad is not None else 0.0
        b_norm = float(wo_lora.b.grad.norm().item()) if wo_lora.b.grad is not None else 0.0
        print(
            f"[smoke step {step}/3] loss={loss.item():.4f} ({dt*1000:.1f} ms, "
            f"grad_a={a_norm:.4f}, grad_b={b_norm:.4f})",
            flush=True,
        )

    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
    print(f"[smoke] peak VRAM allocated on {device}: {vram_gb:.2f} GiB", flush=True)
    ch_emb = make_orthogonal_channel_embedding(0.05, seed=42)
    export_unified_imsa(readout, wo_lora, out_path, layer=23, pass_index=0, channel_embedding=ch_emb)


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2 GPU-0 joint Layer-23 Backbone LoRA + Readout trainer")
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", type=Path, default=Path("data/multistream/adapters/_smoke_stage2.imsa"))
    ap.add_argument("--smoke-test", action="store_true", help="Run end-to-end GPU-0 forward/backward/export verification")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args.model, args.device, args.out)
    else:
        raise SystemExit("Pass --smoke-test to verify Stage 2 on GPU 0 (full cut-shard loader runs once GPU 1 dumps .mscut).")


if __name__ == "__main__":
    main()

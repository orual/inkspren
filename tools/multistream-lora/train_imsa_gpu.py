#!/usr/bin/env python3
"""Production ROCm GPU-0 trainer for Inkspren `.imsa` (IMSA0001) multistream adapters.

Designed for our local 2-GPU pipeline:
  - GPU 1 (RX 9070 XT, gfx1201): runs `inkspren multistream --dump-features`
    at full native IQ3 ROCm speed to produce exact pre-head `f32[2304]` hidden
    states (`.msfeat` binary shards).
  - GPU 0 (RX 6800/6900 XT, gfx1030, 16 GiB): keeps Inkling's full `lm_head`
    (`200,058 x 2,304` FP16 = 0.86 GiB) permanently resident in VRAM and trains
    ALL Tier-A native `.imsa` tensors with exact `k_ms_out_prep` + `patch_logits`
    + `softcap=30.0` full-vocabulary cross-entropy:
      * output_channel_embedding.weight  [7, 2304] f32
      * output_channel_head.w1           [4, rank, 2304] f32
      * output_channel_head.b1           [4, rank] f32
      * output_channel_head.w2           [4, 2304, rank] f32
      * silence_adapter.unembed_delta    [2304] f32, .unembed_bias [1] f32
      * tool_adapter.unembed_delta       [2304] f32, .unembed_bias [1] f32
      * peer_adapter.unembed_delta       [2304] f32, .unembed_bias [1] f32
      * optional orthogonal channel_embedding.weight [7, 2304] f32

Features:
  - Zero-copy memmap multi-shard dataset (scales to tens of millions of rows)
  - Dedicated frozen held-out eval shards (`--val-features`)
  - Per-channel metrics (`thinking`, `user_output`, `agent_msg_output`, `tool_calls`):
    loss, active-token accuracy, silence accuracy, and control-token accuracy
  - Configurable silence loss weighting (`--silence-weight`) & gradient accumulation
  - Warm-start / resume from any existing `.imsa` (`--resume`)
  - Self-verified `IMSA0001` export + JSONL metrics log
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
    DEFAULT_LORA_RANK,
    DEFAULT_PEER_ID,
    DEFAULT_SILENCE_ID,
    DEFAULT_TOOL_ID,
    E,
    MAGIC,
    OUTPUTS,
    parse_adapter,
)
from thermal_guard import ThermalAbortError, ThermalGuard
from weights import Weights

VOCAB = 200_058
SOFTCAP = 30.0
OUT_NAMES = ("thinking", "user_output", "agent_msg_output", "tool_calls")
CTRL_IDS = (DEFAULT_EOM_ID, DEFAULT_TOOL_ID, DEFAULT_PEER_ID)

DEFAULT_IQ3_GGUF = Path(
    "/home/orual/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/"
    "snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf"
)

MSFEAT_MAGIC = b"MSFT0001"
RECORD_DTYPE = np.dtype(
    [
        ("ep_idx", "<u4"),
        ("tick", "<u4"),
        ("channel", "u1"),
        ("slot", "u1"),
        ("reserved", "<u2"),
        ("target", "<u4"),
        ("hidden", "<f4", (E,)),
    ]
)


class MemmapShardSet:
    """Zero-copy memmap view over one or more `.msfeat` shards."""

    def __init__(self, paths: list[Path]) -> None:
        self.shards: list[np.memmap] = []
        self.offsets: list[int] = []
        total = 0
        for p in paths:
            with p.open("rb") as f:
                magic = f.read(8)
                if magic != MSFEAT_MAGIC:
                    raise ValueError(f"{p}: bad magic {magic!r}")
                hdim, n_rows = struct.unpack("<II", f.read(8))
                if hdim != E:
                    raise ValueError(f"{p}: expected hidden_dim={E}, got {hdim}")
            if n_rows == 0:
                continue
            mm = np.memmap(p, mode="r", dtype=RECORD_DTYPE, offset=16, shape=(n_rows,))
            self.shards.append(mm)
            self.offsets.append(total)
            total += n_rows
            print(f"[data] mapped {n_rows:,} supervised rows from {p}", flush=True)
        self.total = total
        self.offsets_arr = np.array(self.offsets, dtype=np.int64)

    def __len__(self) -> int:
        return self.total

    def fetch_batch(
        self, indices: np.ndarray, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(self.shards) == 1:
            rec = self.shards[0][indices]
            h = np.array(rec["hidden"], dtype=np.float32, copy=True)
            ch = np.array(rec["channel"], dtype=np.int64, copy=True)
            sl = np.array(rec["slot"], dtype=np.int64, copy=True)
            tgt = np.array(rec["target"], dtype=np.int64, copy=True)
        else:
            shard_ids = np.searchsorted(self.offsets_arr, indices, side="right") - 1
            b = len(indices)
            h = np.empty((b, E), dtype=np.float32)
            ch = np.empty((b,), dtype=np.int64)
            sl = np.empty((b,), dtype=np.int64)
            tgt = np.empty((b,), dtype=np.int64)
            for s_idx in np.unique(shard_ids):
                mask = shard_ids == s_idx
                local = indices[mask] - self.offsets[s_idx]
                rec = self.shards[s_idx][local]
                h[mask] = rec["hidden"]
                ch[mask] = rec["channel"]
                sl[mask] = rec["slot"]
                tgt[mask] = rec["target"]
        return (
            torch.from_numpy(h).to(device, non_blocking=True),
            torch.from_numpy(ch).to(device, non_blocking=True),
            torch.from_numpy(sl).to(device, non_blocking=True),
            torch.from_numpy(tgt).to(device, non_blocking=True),
        )


def load_lm_head_fp16(gguf_path: Path, device: torch.device, chunk: int = 4096) -> torch.Tensor:
    """Dequantize Inkling's Q5_K output.weight ONCE into resident FP16 VRAM (~0.86 GiB)."""
    t0 = time.monotonic()
    w = Weights(gguf_path)
    out = torch.empty((VOCAB, E), dtype=torch.float16, device=device)
    for start in range(0, VOCAB, chunk):
        end = min(VOCAB, start + chunk)
        rows = w.rows("output.weight", range(start, end))
        out[start:end].copy_(
            torch.from_numpy(np.array(rows, copy=True)).to(
                dtype=torch.float16, device=device, non_blocking=True
            )
        )
    w.close()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    gb = out.numel() * out.element_size() / (1024**3)
    print(
        f"[model] resident FP16 lm_head ({VOCAB}x{E}, {gb:.2f} GiB) on {device} in {time.monotonic() - t0:.2f}s",
        flush=True,
    )
    return out


class ImsaReadoutModule(nn.Module):
    """Exact differentiable mirror of `k_ms_out_prep` + `patch_logits` in multistream.hip."""

    def __init__(self, head_rank: int = 128, n_channels: int = CHANNELS) -> None:
        super().__init__()
        if not 0 <= head_rank <= 128:
            raise ValueError("head_rank must be in 0..128 (native MS_HEAD_RANK_MAX)")
        self.head_rank = head_rank
        self.n_channels = n_channels
        self.output_channel_embedding = nn.Parameter(torch.zeros(n_channels, E, dtype=torch.float32))
        if head_rank > 0:
            self.head_w1 = nn.Parameter(
                torch.randn(OUTPUTS, head_rank, E, dtype=torch.float32) * (1.0 / math.sqrt(E))
            )
            self.head_b1 = nn.Parameter(torch.zeros(OUTPUTS, head_rank, dtype=torch.float32))
            self.head_w2 = nn.Parameter(torch.zeros(OUTPUTS, E, head_rank, dtype=torch.float32))
        else:
            self.head_w1 = None
            self.head_b1 = None
            self.head_w2 = None

        self.silence_unembed_delta = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        self.silence_unembed_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.tool_unembed_delta = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        self.tool_unembed_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))
        self.peer_unembed_delta = nn.Parameter(torch.zeros(E, dtype=torch.float32))
        self.peer_unembed_bias = nn.Parameter(torch.zeros(1, dtype=torch.float32))

    def load_from_imsa(self, path: Path) -> np.ndarray | None:
        """Warm-start all matching readout tensors from an existing IMSA0001 file."""
        parsed = parse_adapter(path.read_bytes())
        directory = parsed["tensors"]
        payload = parsed["payload"]

        def _get(name: str) -> np.ndarray | None:
            t = directory.get(name)
            if t is None:
                return None
            arr = np.frombuffer(
                payload, dtype="<f4", count=int(np.prod(t["shape"])), offset=t["offset"]
            ).copy().reshape(t["shape"])
            return arr

        mapping = [
            ("output_channel_embedding.weight", self.output_channel_embedding),
            ("output_channel_head.w1", self.head_w1),
            ("output_channel_head.b1", self.head_b1),
            ("output_channel_head.w2", self.head_w2),
            ("silence_adapter.unembed_delta", self.silence_unembed_delta),
            ("silence_adapter.unembed_bias", self.silence_unembed_bias),
            ("tool_adapter.unembed_delta", self.tool_unembed_delta),
            ("tool_adapter.unembed_bias", self.tool_unembed_bias),
            ("peer_adapter.unembed_delta", self.peer_unembed_delta),
            ("peer_adapter.unembed_bias", self.peer_unembed_bias),
        ]
        loaded = 0
        with torch.no_grad():
            for name, param in mapping:
                if param is None:
                    continue
                arr = _get(name)
                if arr is not None and list(arr.shape) == list(param.shape):
                    param.copy_(torch.from_numpy(arr))
                    loaded += 1
        print(f"[resume] loaded {loaded} tensors from {path}", flush=True)
        return _get("channel_embedding.weight")

    def forward_logits(
        self,
        h: torch.Tensor,
        channels: torch.Tensor,
        slots: torch.Tensor,
        lm_head_f16: torch.Tensor,
    ) -> torch.Tensor:
        val = h + self.output_channel_embedding[channels]
        if self.head_rank > 0:
            w1 = self.head_w1[slots]
            b1 = self.head_b1[slots]
            w2 = self.head_w2[slots]
            u = torch.bmm(w1, h.unsqueeze(-1)).squeeze(-1) + b1
            z = F.silu(u)
            delta = torch.bmm(w2, z.unsqueeze(-1)).squeeze(-1)
            val = val + delta

        # Straight-through FP16 rounding matching `ms_f16_round` in k_ms_out_prep.
        val_half = (val.half().float() - val).detach() + val
        raw = F.linear(val_half.half(), lm_head_f16).float()

        # Exact `patch_logits` using unrounded f32 `val`.
        raw[:, DEFAULT_SILENCE_ID] = (
            raw[:, DEFAULT_SILENCE_ID] + val @ self.silence_unembed_delta + self.silence_unembed_bias
        )
        raw[:, DEFAULT_TOOL_ID] = (
            raw[:, DEFAULT_TOOL_ID] + val @ self.tool_unembed_delta + self.tool_unembed_bias
        )
        raw[:, DEFAULT_PEER_ID] = (
            raw[:, DEFAULT_PEER_ID] + val @ self.peer_unembed_delta + self.peer_unembed_bias
        )
        return SOFTCAP * torch.tanh(raw / SOFTCAP)


def make_orthogonal_channel_embedding(scale: float, seed: int, n_channels: int = CHANNELS) -> np.ndarray:
    """Create unit-orthogonal [n_channels, 2304] channel identity vectors scaled by ``scale``."""
    rng = np.random.RandomState(seed)
    mat = rng.randn(n_channels, E).astype(np.float32)
    q, _ = np.linalg.qr(mat.T)
    return (q.T[:n_channels] * scale).astype("<f4")


def weighted_ce_loss(
    logits: torch.Tensor, target: torch.Tensor, silence_weight: float
) -> torch.Tensor:
    per_row = F.cross_entropy(logits, target, reduction="none")
    if silence_weight == 1.0:
        return per_row.mean()
    w = torch.where(
        target == DEFAULT_SILENCE_ID,
        torch.full_like(per_row, silence_weight),
        torch.ones_like(per_row),
    )
    return (per_row * w).sum() / w.sum().clamp_min(1e-6)


def export_imsa_v1(
    module: ImsaReadoutModule,
    out_path: Path,
    *,
    native_framing: bool = True,
    channel_embedding: np.ndarray | None = None,
    channels_layout: list[dict] | None = None,
) -> None:
    """Write a native `IMSA0001` archive and self-verify with `export.parse_adapter`."""
    tensors_np: list[tuple[str, np.ndarray]] = []
    if channel_embedding is not None:
        tensors_np.append(("channel_embedding.weight", channel_embedding.astype("<f4")))
    tensors_np.append(
        ("output_channel_embedding.weight", module.output_channel_embedding.detach().cpu().numpy().astype("<f4"))
    )
    if module.head_rank > 0:
        tensors_np.append(("output_channel_head.w1", module.head_w1.detach().cpu().numpy().astype("<f4")))
        tensors_np.append(("output_channel_head.b1", module.head_b1.detach().cpu().numpy().astype("<f4")))
        tensors_np.append(("output_channel_head.w2", module.head_w2.detach().cpu().numpy().astype("<f4")))
    tensors_np.extend(
        [
            ("silence_adapter.unembed_delta", module.silence_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("silence_adapter.unembed_bias", module.silence_unembed_bias.detach().cpu().numpy().astype("<f4")),
            ("tool_adapter.unembed_delta", module.tool_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("tool_adapter.unembed_bias", module.tool_unembed_bias.detach().cpu().numpy().astype("<f4")),
            ("peer_adapter.unembed_delta", module.peer_unembed_delta.detach().cpu().numpy().astype("<f4")),
            ("peer_adapter.unembed_bias", module.peer_unembed_bias.detach().cpu().numpy().astype("<f4")),
        ]
    )

    payload = bytearray()
    directory: list[dict] = []
    for name, arr in tensors_np:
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
                "dtype": "f32",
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
        "lora_rank": DEFAULT_LORA_RANK,
        "lora_alpha": DEFAULT_LORA_ALPHA,
        "out_head_rank": module.head_rank,
        "tensors": directory,
    }
    if channels_layout is not None:
        header["channels"] = channels_layout
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + bytes(payload)
    parse_adapter(blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    print(f"[export] wrote verified IMSA0001 adapter ({len(blob) / 1024**2:.2f} MiB) -> {out_path}", flush=True)


@torch.no_grad()
def evaluate(
    module: ImsaReadoutModule,
    lm_head_f16: torch.Tensor,
    dataset: MemmapShardSet,
    indices: np.ndarray,
    device: torch.device,
    batch_size: int = 64,
) -> dict:
    module.eval()
    total_loss = 0.0
    total_n = 0
    sil_ok, sil_n = 0, 0
    tok_ok, tok_n = 0, 0
    ctrl_ok, ctrl_n = 0, 0

    ch_stats = {
        slot: {"loss": 0.0, "n": 0, "tok_ok": 0, "tok_n": 0, "sil_ok": 0, "sil_n": 0}
        for slot in range(OUTPUTS)
    }

    for i in range(0, len(indices), batch_size):
        idx = indices[i : i + batch_size]
        h, ch, sl, tgt = dataset.fetch_batch(idx, device)
        logits = module.forward_logits(h, ch, sl, lm_head_f16)
        losses = F.cross_entropy(logits, tgt, reduction="none")
        preds = logits.argmax(dim=-1)

        total_loss += float(losses.sum().item())
        total_n += len(idx)

        is_sil = tgt == DEFAULT_SILENCE_ID
        is_ctrl = (tgt == DEFAULT_EOM_ID) | (tgt == DEFAULT_TOOL_ID) | (tgt == DEFAULT_PEER_ID)
        correct = preds == tgt

        sil_n += int(is_sil.sum().item())
        sil_ok += int((correct & is_sil).sum().item())
        tok_n += int((~is_sil).sum().item())
        tok_ok += int((correct & (~is_sil)).sum().item())
        ctrl_n += int(is_ctrl.sum().item())
        ctrl_ok += int((correct & is_ctrl).sum().item())

        for slot in range(OUTPUTS):
            m = sl == slot
            cnt = int(m.sum().item())
            if cnt == 0:
                continue
            cs = ch_stats[slot]
            cs["loss"] += float(losses[m].sum().item())
            cs["n"] += cnt
            cs["sil_n"] += int((m & is_sil).sum().item())
            cs["sil_ok"] += int((m & is_sil & correct).sum().item())
            cs["tok_n"] += int((m & (~is_sil)).sum().item())
            cs["tok_ok"] += int((m & (~is_sil) & correct).sum().item())

    per_channel = {}
    for slot, name in enumerate(OUT_NAMES):
        cs = ch_stats[slot]
        per_channel[name] = {
            "loss": round(cs["loss"] / max(1, cs["n"]), 4),
            "tok_acc": round(cs["tok_ok"] / max(1, cs["tok_n"]), 4),
            "sil_acc": round(cs["sil_ok"] / max(1, cs["sil_n"]), 4),
            "n": cs["n"],
        }

    return {
        "loss": round(total_loss / max(1, total_n), 4),
        "tok_acc": round(tok_ok / max(1, tok_n), 4),
        "sil_acc": round(sil_ok / max(1, sil_n), 4),
        "ctrl_acc": round(ctrl_ok / max(1, ctrl_n), 4),
        "n": total_n,
        "per_channel": per_channel,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Production ROCm GPU-0 trainer for native Inkspren .imsa adapters")
    ap.add_argument("--features", type=Path, nargs="+", required=True, help="Train .msfeat shard(s)")
    ap.add_argument("--val-features", type=Path, nargs="*", default=None, help="Optional frozen held-out eval .msfeat shard(s)")
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--out", type=Path, required=True, help="Output .imsa adapter path")
    ap.add_argument("--resume", type=Path, default=None, help="Optional existing .imsa checkpoint to warm-start from")
    ap.add_argument("--metrics-out", type=Path, default=None, help="Optional JSONL training metrics log")
    ap.add_argument("--device", default="cuda:0", help="PyTorch ROCm device (cuda:0 = RX 6800/6900 XT)")
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--silence-weight", type=float, default=0.5, help="Loss weight on SILENCE targets (default 0.5)")
    ap.add_argument(
        "--init-channel-emb-scale",
        type=float,
        default=0.0,
        help="Optional orthogonal channel_embedding.weight scale to embed in exported .imsa (e.g. 0.05)",
    )
    ap.add_argument("--val-fraction", type=float, default=0.05, help="Used only when --val-features is omitted")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)
    thermal = ThermalGuard(card="card1")
    print(f"[init] training on {device} ({torch.cuda.get_device_name(device)}) | {thermal.status_str()}", flush=True)

    train_ds = MemmapShardSet(args.features)
    if args.val_features:
        val_ds = MemmapShardSet(args.val_features)
        train_idx = np.arange(len(train_ds), dtype=np.int64)
        val_idx = np.arange(len(val_ds), dtype=np.int64)
    else:
        val_ds = train_ds
        perm = np.random.RandomState(args.seed).permutation(len(train_ds))
        n_val = max(1, int(len(train_ds) * args.val_fraction)) if len(train_ds) > 10 else 0
        val_idx = perm[:n_val]
        train_idx = perm[n_val:]
    print(f"[data] train_rows={len(train_idx):,} val_rows={len(val_idx):,}", flush=True)

    lm_head_f16 = load_lm_head_fp16(args.model, device)
    module = ImsaReadoutModule(head_rank=args.head_rank).to(device)
    channel_emb: np.ndarray | None = None
    if args.resume is not None:
        channel_emb = module.load_from_imsa(args.resume)
    if channel_emb is None and args.init_channel_emb_scale > 0.0:
        channel_emb = make_orthogonal_channel_embedding(args.init_channel_emb_scale, args.seed)
        print(f"[init] created orthogonal channel_embedding.weight (scale={args.init_channel_emb_scale})", flush=True)

    n_params = sum(p.numel() for p in module.parameters())
    print(f"[model] trainable .imsa params: {n_params:,} (head_rank={args.head_rank})", flush=True)

    metrics_fp = None
    if args.metrics_out:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        metrics_fp = args.metrics_out.open("a", encoding="utf-8")

    def _log_metric(rec: dict) -> None:
        if metrics_fp is not None:
            metrics_fp.write(json.dumps(rec) + "\n")
            metrics_fp.flush()

    if len(val_idx) > 0:
        m0 = evaluate(module, lm_head_f16, val_ds, val_idx, device, args.batch_size)
        print(
            f"[epoch 0/init] val_loss={m0['loss']:.4f} tok_acc={m0['tok_acc']:.3f} "
            f"sil_acc={m0['sil_acc']:.3f} ctrl_acc={m0['ctrl_acc']:.3f}",
            flush=True,
        )
        _log_metric({"epoch": 0, "val": m0})

    opt = torch.optim.AdamW(module.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    micro_per_epoch = max(1, (len(train_idx) + args.batch_size - 1) // args.batch_size)
    opt_steps = max(1, args.epochs * ((micro_per_epoch + args.grad_accum - 1) // args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=opt_steps, eta_min=args.lr * 0.05)

    rng = np.random.RandomState(args.seed + 1)
    best_val = float("inf")
    t_train = time.monotonic()

    for epoch in range(1, args.epochs + 1):
        module.train()
        order = rng.permutation(train_idx)
        ep_loss = 0.0
        ep_n = 0
        t_ep = time.monotonic()
        opt.zero_grad(set_to_none=True)
        accum_count = 0

        for step_i, i in enumerate(range(0, len(order), args.batch_size)):
            idx = order[i : i + args.batch_size]
            h, ch, sl, tgt = train_ds.fetch_batch(idx, device)
            logits = module.forward_logits(h, ch, sl, lm_head_f16)
            loss = weighted_ce_loss(logits, tgt, args.silence_weight)
            (loss / args.grad_accum).backward()
            accum_count += 1

            if accum_count >= args.grad_accum or (i + args.batch_size >= len(order)):
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                accum_count = 0

            ep_loss += float(loss.item()) * len(idx)
            ep_n += len(idx)
            try:
                thermal.check(sync_fn=(lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else None)
            except ThermalAbortError as exc:
                print(f"[thermal] {exc} — saving emergency checkpoint!", flush=True)
                export_imsa_v1(module, args.out, native_framing=True, channel_embedding=channel_emb)
                raise

        dt = time.monotonic() - t_ep
        tr_loss = ep_loss / max(1, ep_n)
        rec = {"epoch": epoch, "train_loss": round(tr_loss, 4), "rows_per_sec": round(ep_n / max(dt, 1e-6), 1)}
        msg = f"[epoch {epoch}/{args.epochs}] train_loss={tr_loss:.4f} ({rec['rows_per_sec']:.0f} rows/s, {dt:.2f}s, {thermal.status_str()})"

        if len(val_idx) > 0:
            mv = evaluate(module, lm_head_f16, val_ds, val_idx, device, args.batch_size)
            rec["val"] = mv
            ch_summary = " ".join(
                f"{k[:4]}:{v['tok_acc']:.2f}/{v['sil_acc']:.2f}" for k, v in mv["per_channel"].items()
            )
            msg += (
                f" | val_loss={mv['loss']:.4f} tok={mv['tok_acc']:.3f} "
                f"sil={mv['sil_acc']:.3f} ctrl={mv['ctrl_acc']:.3f} [{ch_summary}]"
            )
            if mv["loss"] < best_val:
                best_val = mv["loss"]
                export_imsa_v1(module, args.out, native_framing=True, channel_embedding=channel_emb)
        print(msg, flush=True)
        _log_metric(rec)

    if len(val_idx) == 0:
        export_imsa_v1(module, args.out, native_framing=True, channel_embedding=channel_emb)
    if metrics_fp is not None:
        metrics_fp.close()
    print(f"[done] total training wall: {time.monotonic() - t_train:.2f}s", flush=True)


if __name__ == "__main__":
    main()

"""Offline A/B experiment on archived NVMe shards (runs on GPU[0] RX 6900 XT):
Tests Far-Only Masked KL + Max-Head Retrieval-Head Distillation starting from step 1120.

Evaluates BEFORE and AFTER on held-out val_mrcr8_300 & val_mrcr8_301 across:
  - full_p24 / full_p64 (standard all-token mean-head metric)
  - far_mean_p24 / far_mean_p64 (far-only k>=256 & q-k>=2048, mean over Q heads)
  - far_max_p24 / far_max_p64 (far-only k>=256 & q-k>=2048, max over Q heads = retrieval heads!)
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import random
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import IndexerConfig, InklingLightningIndexer, compute_recall_metrics
from shard_compress import decompress_shard_q8
from shard_io import _KV8_BIT_WEIGHTS, load_tap_shard


SINK_TOK = 256
LOCAL_WIN = 2048
PAGE_ROWS = 128


def thermal_guard_6900xt(max_junc_c: float = 78.0) -> None:
    """Brief cooldown if 6900 XT (card1) junction exceeds max_junc_c."""
    paths = glob.glob("/sys/class/drm/card1/device/hwmon/hwmon*/temp2_input")
    if not paths:
        return
    p = Path(paths[0])
    while True:
        try:
            c = int(p.read_text().strip()) / 1000.0
        except OSError:
            return
        if c <= max_junc_c:
            return
        time.sleep(0.5)


def visit_tensors_rich(
    shard, visit_idx: int, device: torch.device
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Compute h_k, h_q, q_pos, and three teacher targets on `device`:
      - full_mean_p: standard all-token mean-head target
      - far_mean_p:  far-only (k>=256 & q-k>=2048) renormalized mean-head target
      - far_max_p:   far-only (k>=256 & q-k>=2048) renormalized max-head target
      - far_mask:    [M, L] bool mask of far tokens
      - far_frac:    scalar fraction of raw teacher mass in far region
    """
    v = visit_idx
    L = shard.seq_len
    M = shard.num_queries
    NH = shard.n_heads
    NKV = shard.n_kv
    G = NH // NKV
    HD = shard.head_dim

    q_pos = torch.from_numpy(shard.q_pos.astype(np.int64, copy=True)).to(device)
    h_k = torch.from_numpy(np.array(shard.h_k[v], copy=True)).to(device=device, dtype=torch.float32)
    h_q = torch.from_numpy(np.array(shard.h_q[v], copy=True)).to(device=device, dtype=torch.float32)

    q_sc = torch.from_numpy(np.array(shard.q_scaled[v], copy=True)).to(device=device, dtype=torch.float32)
    r_sc = torch.from_numpy(np.array(shard.r_scaled[v], copy=True)).to(device=device, dtype=torch.float32)
    relb = torch.from_numpy(np.array(shard.relbias[v], copy=True)).to(device=device, dtype=torch.float32)
    sink = torch.from_numpy(np.array(shard.sink[v], copy=True)).to(device=device, dtype=torch.float32)

    if shard.is_kv8:
        k_i8 = torch.from_numpy(np.array(shard.k_raw[v], copy=True)).to(device=device)
        bits = k_i8[..., :8].to(torch.int32) & 1
        code = (bits * _KV8_BIT_WEIGHTS.to(device)).sum(dim=-1, dtype=torch.int32)
        scale_bits = ((((code >> 3) + 110) << 23) | ((code & 7) << 20)).to(torch.int32)
        scale = scale_bits.view(torch.float32)
        k_f32 = k_i8.to(torch.float32) * scale.unsqueeze(-1)
    else:
        k_f32 = torch.from_numpy(np.array(shard.k_raw[v], copy=True)).to(device=device, dtype=torch.float32)

    q_sc = q_sc.view(M, NKV, G, HD)
    r_sc = r_sc.view(M, NKV, G, shard.n_rel)
    sink = sink.view(M, NKV, G)

    key_pos = torch.arange(L, device=device)
    causal = key_pos.unsqueeze(0) <= q_pos.unsqueeze(1)
    far_mask = (key_pos.unsqueeze(0) >= SINK_TOK) & ((q_pos.unsqueeze(1) - key_pos.unsqueeze(0)) >= LOCAL_WIN)
    q_pos_list = q_pos.tolist()

    target_sum = torch.zeros((M, L), dtype=torch.float32, device=device)
    target_max = torch.zeros((M, L), dtype=torch.float32, device=device)
    for g in range(NKV):
        qg = q_sc[:, g, :, :].reshape(M * G, HD)
        kg = k_f32[g]
        logits = torch.matmul(qg, kg.t()).view(M, G, L)
        rb_mg = torch.matmul(r_sc[:, g, :, :], relb.t())
        for m, qp in enumerate(q_pos_list):
            p0 = max(0, qp - shard.rel_ext + 1)
            span = qp - p0 + 1
            logits[m, :, p0 : qp + 1] += rb_mg[m, :, :span].flip(-1)
        logits = logits - sink[:, g, :].unsqueeze(-1)
        logits.masked_fill_(~causal.unsqueeze(1), float("-inf"))
        mx = torch.clamp(logits.amax(dim=-1, keepdim=True), min=0.0)
        exp_l = torch.exp(logits - mx)
        denom = exp_l.sum(dim=-1, keepdim=True) + torch.exp(-mx)
        probs = exp_l / denom.clamp(min=1e-12)
        target_sum += probs.sum(dim=1)
        target_max = torch.maximum(target_max, probs.amax(dim=1))

    full_mean_p = target_sum / target_sum.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    far_frac = (full_mean_p * far_mask.float()).sum(dim=-1).mean().item()

    far_sum = target_sum * far_mask.float()
    far_mean_p = far_sum / far_sum.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    far_mx = target_max * far_mask.float()
    far_max_p = far_mx / far_mx.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    return h_k, h_q, q_pos, full_mean_p, far_mean_p, far_max_p, far_mask, far_frac


def far_kl_loss(
    logits: torch.Tensor,
    target_p: torch.Tensor,
    far_mask: torch.Tensor,
    page_aux_weight: float = 0.50,
) -> torch.Tensor:
    """Far-only masked token KL + far-only page-max ListNet KL."""
    # Only supervise rows that actually have far tokens
    has_far = far_mask.any(dim=-1)
    if not has_far.any():
        return logits.sum() * 0.0
    l_far = logits[has_far].masked_fill(~far_mask[has_far], float("-inf"))
    t_far = target_p[has_far]
    log_q = F.log_softmax(l_far, dim=-1)
    t_clamped = t_far.clamp(min=1e-12)
    tok_kl = (t_far * (torch.log(t_clamped) - torch.where(far_mask[has_far], log_q, torch.zeros_like(log_q)))).sum(dim=-1).mean()

    if page_aux_weight <= 0.0:
        return tok_kl

    M, L = l_far.shape
    npages = (L + PAGE_ROWS - 1) // PAGE_ROWS
    pad = npages * PAGE_ROWS - L
    if pad > 0:
        l_pad = F.pad(l_far, (0, pad), value=float("-inf"))
        t_pad = F.pad(t_far, (0, pad), value=0.0)
        m_pad = F.pad(far_mask[has_far], (0, pad), value=False)
    else:
        l_pad, t_pad, m_pad = l_far, t_far, far_mask[has_far]
    p_logits = l_pad.view(M, npages, PAGE_ROWS).amax(dim=-1)
    p_valid = m_pad.view(M, npages, PAGE_ROWS).any(dim=-1)
    p_logits = p_logits.masked_fill(~p_valid, float("-inf"))
    p_target = t_pad.view(M, npages, PAGE_ROWS).sum(dim=-1)
    p_target = p_target / p_target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    p_log_q = F.log_softmax(p_logits, dim=-1)
    p_kl = (p_target * (torch.log(p_target.clamp(min=1e-12)) - torch.where(p_valid, p_log_q, torch.zeros_like(p_log_q)))).sum(dim=-1).mean()
    return tok_kl + page_aux_weight * p_kl


@torch.no_grad()
def eval_rich(model: InklingLightningIndexer, val_paths: List[Path], device: torch.device) -> Dict[str, float]:
    model.eval()
    acc: Dict[str, List[float]] = {k: [] for k in (
        "far_frac", "full_p24", "full_p64", "far_mean_p24", "far_mean_p64", "far_max_p24", "far_max_p64", "far_max_kl"
    )}
    for vp in val_paths:
        with load_tap_shard(vp) as s:
            for v in range(s.num_visits):
                h_k, h_q, q_pos, full_p, far_mean_p, far_max_p, far_mask, far_frac = visit_tensors_rich(s, v, device)
                logits = model.forward_visit(v, h_k, q_pos, h_q=h_q, quantize=True, leaky_slope=0.0)
                m_full = compute_recall_metrics(logits, full_p, page_rows=PAGE_ROWS)

                has_far = far_mask.any(dim=-1)
                l_far = logits[has_far].masked_fill(~far_mask[has_far], float("-inf"))
                m_fmean = compute_recall_metrics(l_far, far_mean_p[has_far], page_rows=PAGE_ROWS)
                m_fmax = compute_recall_metrics(l_far, far_max_p[has_far], page_rows=PAGE_ROWS)
                kl_fmax = far_kl_loss(logits, far_max_p, far_mask, page_aux_weight=0.0).item()

                acc["far_frac"].append(far_frac)
                acc["full_p24"].append(m_full["recall_page@24"])
                acc["full_p64"].append(m_full["recall_page@64"])
                acc["far_mean_p24"].append(m_fmean["recall_page@24"])
                acc["far_mean_p64"].append(m_fmean["recall_page@64"])
                acc["far_max_p24"].append(m_fmax["recall_page@24"])
                acc["far_max_p64"].append(m_fmax["recall_page@64"])
                acc["far_max_kl"].append(kl_fmax)
                del h_k, h_q, q_pos, full_p, far_mean_p, far_max_p, far_mask, logits
        torch.cuda.empty_cache()
    return {k: sum(v) / max(len(v), 1) for k, v in acc.items()}


def _drop_page_cache(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    except OSError:
        pass


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-in", default="tools/indexer_distill/checkpoints/indexer_latest.safetensors")
    ap.add_argument("--ckpt-out", default="tools/indexer_distill/checkpoints/indexer_far_maxhead.safetensors")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--include-qshard", action="store_true")
    ap.add_argument("--max-shards", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda")
    ckpt_in = Path(args.ckpt_in)
    ckpt_out = Path(args.ckpt_out)
    ckpt_best = ckpt_out.with_name(ckpt_out.stem + "_best.safetensors")
    with safe_open(ckpt_in, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    cfg = IndexerConfig(
        hidden_size=int(meta.get("hidden_size", 2304)),
        num_visits=int(meta.get("num_visits", 8)),
        num_heads=int(meta.get("num_heads", 8)),
        head_dim=int(meta.get("head_dim", 128)),
    )
    model = InklingLightningIndexer(cfg).to(device)
    raw_sd = load_file(str(ckpt_in))
    model.load_state_dict({k.replace("visit.", "visits."): v.float() for k, v in raw_sd.items()}, strict=True)

    val_paths = [
        Path("/run/media/orual/Data/indexer_shards/val/val_mrcr8_300.bin"),
        Path("/run/media/orual/Data/indexer_shards/val/val_mrcr8_301.bin"),
    ]
    train_shards: List[Path] = []
    for d in [Path("/run/media/orual/Data/indexer_shards"), Path("/home/orual/indexer_shards")]:
        if d.exists():
            train_shards.extend(sorted(d.glob("step*.bin")))
            if args.include_qshard:
                train_shards.extend(sorted(d.glob("step*.qshard.zst")))
    if args.max_shards > 0:
        train_shards = train_shards[: args.max_shards]
    total_steps = len(train_shards) * args.epochs
    print(
        f"[ab-far-maxhead] loaded {ckpt_in} | {len(train_shards)} archived shards x {args.epochs} epochs "
        f"= {total_steps} steps | lr={args.lr} | device={device}",
        flush=True,
    )

    before = eval_rich(model, val_paths, device)
    best_score = before["far_max_p24"] + before["far_mean_p24"]
    print(
        f"[BEFORE] far_mass={before['far_frac']*100:.1f}% | "
        f"full_p24={before['full_p24']:.3f} full_p64={before['full_p64']:.3f} | "
        f"far_mean_p24={before['far_mean_p24']:.3f} far_mean_p64={before['far_mean_p64']:.3f} | "
        f"far_max_p24={before['far_max_p24']:.3f} far_max_p64={before['far_max_p64']:.3f} far_max_kl={before['far_max_kl']:.3f}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    t0 = time.monotonic()
    tmp_dir = Path(tempfile.mkdtemp(prefix="qshard_ft_"))
    tmp_bin = tmp_dir / "shard.bin"
    step = 0
    try:
        for epoch in range(args.epochs):
            rng = random.Random(42 + epoch)
            order = list(train_shards)
            rng.shuffle(order)
            for sp in order:
                step += 1
                thermal_guard_6900xt(78.0)
                lr = args.lr * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(total_steps, 1)))
                for pg in opt.param_groups:
                    pg["lr"] = max(lr, 1e-5)

                if sp.name.endswith(".qshard.zst"):
                    decompress_shard_q8(sp, tmp_bin, zstd_threads=2)
                    load_path = tmp_bin
                else:
                    load_path = sp

                model.train()
                opt.zero_grad()
                tot_loss = 0.0
                with load_tap_shard(load_path) as s:
                    L = s.seq_len
                    for v in range(s.num_visits):
                        h_k, h_q, q_pos, _full_p, far_mean_p, far_max_p, far_mask, _ff = visit_tensors_rich(s, v, device)
                        target_mix = 0.5 * far_max_p + 0.5 * far_mean_p
                        logits = model.forward_visit(v, h_k, q_pos, h_q=h_q, quantize=True, leaky_slope=0.0)
                        loss = far_kl_loss(logits, target_mix, far_mask, page_aux_weight=0.50) / s.num_visits
                        loss.backward()
                        tot_loss += loss.item()
                        del h_k, h_q, q_pos, _full_p, far_mean_p, far_max_p, far_mask, target_mix, logits, loss
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                torch.cuda.empty_cache()
                _drop_page_cache(sp)
                if load_path == tmp_bin and tmp_bin.exists():
                    tmp_bin.unlink()

                if step % args.eval_every == 0 or step == total_steps:
                    ev = eval_rich(model, val_paths, device)
                    dt = time.monotonic() - t0
                    score = ev["far_max_p24"] + ev["far_mean_p24"]
                    tag = ""
                    if score > best_score:
                        best_score = score
                        model.save_safetensors(ckpt_best)
                        tag = " *BEST*"
                    print(
                        f"[FT step {step:3d}/{total_steps} ep={epoch+1}] L={L:5d} loss={tot_loss:.3f} lr={lr:.1e} ({dt:.0f}s) | "
                        f"full_p24={ev['full_p24']:.3f} | "
                        f"far_mean_p24={ev['far_mean_p24']:.3f} far_mean_p64={ev['far_mean_p64']:.3f} | "
                        f"far_max_p24={ev['far_max_p24']:.3f} far_max_p64={ev['far_max_p64']:.3f} far_max_kl={ev['far_max_kl']:.3f}{tag}",
                        flush=True,
                    )
    finally:
        if tmp_bin.exists():
            tmp_bin.unlink()
        try:
            tmp_dir.rmdir()
        except OSError:
            pass

    model.save_safetensors(ckpt_out)
    print(f"[ab-far-maxhead] saved {ckpt_out} (best={ckpt_best})", flush=True)


if __name__ == "__main__":
    main()

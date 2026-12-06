#!/usr/bin/env python3
"""Asymmetric 2-GPU Parameter-Server trainer for full-model 48-slot QLoRA.

Runs one independent GPU worker process per ROCm/CUDA device (e.g. `cuda:1` RX 9070 XT
and `cuda:0` RX 6900 XT) coordinated by a lightweight CPU Parameter Server:

  - CPU Master owns canonical FP32 adapter/readout weights + AdamW optimizer (~26-100 MiB).
  - Pre-allocated POSIX shared-memory flat buffers (`shared_weights[w]`, `shared_grads[w]`)
    transfer weights and gradients in <2 ms with zero FD leaks and zero locks.
  - Pull-based RPC: each worker pulls the latest canonical weights before every episode,
    runs full 48-slot checkpointed forward/backward (BF16 boundaries by default), pushes
    its gradient, and immediately receives fresh weights + the next episode.
  - Asymmetric & thermal-safe: faster `cuda:1` never blocks on `cuda:0`. If `cuda:0`
    pauses for cooldown or hits hard `ThermalAbortError`, `cuda:1` keeps training
    uninterrupted. Staleness damping `1 / (1 + staleness_decay * tau)` gently down-weights
    stale gradients from the slower card.
  - Strict VRAM guardrails on both GPUs (default `0.78` on `cuda:1` to protect the desktop
    compositor, `0.85` on `cuda:0` for headroom).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.multiprocessing as mp

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from export import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    DEFAULT_SILENCE_ID,
    MAX_LORA_RANK,
)
from thermal_guard import ThermalAbortError, ThermalGuard
from train_full_qlora_gpu import (
    FullBackboneAdapters,
    FullGroupedPackedStore,
    FullWeights,
    build_episode_rows,
    chunked_readout_loss_and_backward,
    detect_layout,
    ensure_packed_module,
    evaluate_jsonl,
    export_full_imsa,
    forward_full_model,
    parse_ckpt_dtype,
    parse_layer_spec,
    parse_sites,
    parse_sparse_ids,
)
from train_imsa_gpu import DEFAULT_IQ3_GGUF, ImsaReadoutModule, VOCAB


# ---------------------------------------------------------------------------
# Flat parameter / gradient packing helpers
# ---------------------------------------------------------------------------


@torch.no_grad()
def pack_params(params: list[torch.nn.Parameter], dst: torch.Tensor) -> None:
    off = 0
    for p in params:
        n = p.numel()
        dst[off : off + n].copy_(p.detach().reshape(-1))
        off += n


@torch.no_grad()
def unpack_params(src_cpu: torch.Tensor, params: list[torch.nn.Parameter], device: torch.device) -> None:
    flat_gpu = src_cpu.to(device, non_blocking=False)
    off = 0
    for p in params:
        n = p.numel()
        p.copy_(flat_gpu[off : off + n].view_as(p))
        off += n


@torch.no_grad()
def pack_grads_to_cpu(params: list[torch.nn.Parameter], dst_cpu: torch.Tensor, device: torch.device) -> None:
    flat_gpu = torch.empty(dst_cpu.numel(), dtype=torch.float32, device=device)
    off = 0
    for p in params:
        n = p.numel()
        if p.grad is not None:
            flat_gpu[off : off + n].copy_(p.grad.detach().reshape(-1))
        else:
            flat_gpu[off : off + n].zero_()
        off += n
    dst_cpu.copy_(flat_gpu.cpu())


@torch.no_grad()
def assign_flat_grads(src_cpu: torch.Tensor, params: list[torch.nn.Parameter]) -> None:
    off = 0
    for p in params:
        n = p.numel()
        g = src_cpu[off : off + n].view_as(p).clone()
        p.grad = g
        off += n


def index_jsonl_offsets(path: Path) -> list[int]:
    offsets: list[int] = []
    with path.open("rb") as f:
        while True:
            off = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                offsets.append(off)
    return offsets


def read_jsonl_at(f, offset: int) -> dict[str, Any]:
    f.seek(offset)
    return json.loads(f.readline().decode("utf-8"))


# ---------------------------------------------------------------------------
# Worker configuration & process entry point
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkerConfig:
    worker_id: int
    device_str: str
    model_path: str
    packed_module: str | None
    eval_jsonl: str | None
    cache_gib: float
    vram_fraction: float
    max_ticks: int
    eval_max_episodes: int | None
    batch_size: int
    silence_weight: float
    n_channels: int
    sparse_ids: tuple[int, ...]
    lora_layers: tuple[int, ...]
    lora_sites: tuple[str, ...]
    lora_rank: int
    lora_alpha: float
    head_rank: int
    train_channel_emb: bool
    init_channel_emb_scale: float
    ckpt_dtype_str: str
    seed: int
    thermal_pause_junction: float
    thermal_resume_junction: float
    thermal_abort_junction: float
    thermal_check_slots: int
    thermal_min_cooldown_s: float
    thermal_abort_cooldown_s: float
    cooldown_between_eps: float
    expected_n_params: int


def worker_main(
    cfg: WorkerConfig,
    cmd_queue: mp.Queue,
    result_queue: mp.Queue,
    shared_weights: torch.Tensor,
    shared_grads: torch.Tensor,
) -> None:
    # Workers ignore SIGINT so coordinator handles Ctrl+C cleanly and sends ("stop",).
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    device = torch.device(cfg.device_str)
    torch.cuda.set_device(device)
    if 0.0 < cfg.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(cfg.vram_fraction, device)
    torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(cfg.seed + cfg.worker_id)

    dev_idx = device.index if device.index is not None else 0
    thermal = (
        ThermalGuard(
            card="card1",
            pause_junction=cfg.thermal_pause_junction,
            resume_junction=cfg.thermal_resume_junction,
            abort_junction=cfg.thermal_abort_junction,
            check_interval_steps=1,
            min_cooldown_s=cfg.thermal_min_cooldown_s,
            log_every=20,
        )
        if dev_idx == 0
        else None
    )
    ckpt_dtype = parse_ckpt_dtype(cfg.ckpt_dtype_str)
    sparse_ids = frozenset(cfg.sparse_ids)

    reader = None
    store = None
    try:
        props = torch.cuda.get_device_properties(device)
        print(
            f"[worker {cfg.worker_id} {cfg.device_str}] init {props.name} "
            f"({getattr(props, 'gcnArchName', 'unknown')}, vram_cap={cfg.vram_fraction:.2f}, "
            f"cache={cfg.cache_gib:.1f}GiB, max_ticks={cfg.max_ticks}, ckpt={cfg.ckpt_dtype_str})"
            + (f" | thermal={thermal.status_str()}" if thermal else ""),
            flush=True,
        )

        mod_path = ensure_packed_module(device, Path(cfg.packed_module) if cfg.packed_module else None)
        reader = FullWeights(Path(cfg.model_path))
        store = FullGroupedPackedStore(
            reader,
            device,
            int(cfg.cache_gib * (1024**3)),
            mod_path,
            fused=True,
            automatic=False,
        )
        lm_head_f16 = store.load_lm_head_fp16(VOCAB)

        adapters = FullBackboneAdapters(
            n_channels=cfg.n_channels,
            train_channel_emb=cfg.train_channel_emb,
            init_channel_emb_scale=cfg.init_channel_emb_scale,
            seed=cfg.seed,
            lora_layers=list(cfg.lora_layers),
            lora_sites=list(cfg.lora_sites),
            lora_rank=cfg.lora_rank,
            lora_alpha=cfg.lora_alpha,
        ).to(device)
        readout = ImsaReadoutModule(head_rank=cfg.head_rank, n_channels=cfg.n_channels).to(device)
        trainable_params = [p for p in list(adapters.parameters()) + list(readout.parameters()) if p.requires_grad]
        n_params = sum(p.numel() for p in trainable_params)
        if n_params != cfg.expected_n_params:
            raise RuntimeError(f"worker {cfg.worker_id} param count mismatch: {n_params} != {cfg.expected_n_params}")

        result_queue.put(("ready", cfg.worker_id, cfg.device_str))

        while True:
            cmd = cmd_queue.get()
            tag = cmd[0]
            if tag == "stop":
                break

            if tag == "eval":
                _, version, weights_updated = cmd
                if weights_updated:
                    unpack_params(shared_weights, trainable_params, device)
                assert cfg.eval_jsonl is not None
                ev = evaluate_jsonl(
                    Path(cfg.eval_jsonl),
                    store,
                    adapters,
                    readout,
                    lm_head_f16,
                    device,
                    n_channels=cfg.n_channels,
                    max_ticks=cfg.max_ticks,
                    max_episodes=cfg.eval_max_episodes,
                    sparse_ids=sparse_ids,
                    batch_size=cfg.batch_size,
                    silence_weight=cfg.silence_weight,
                    thermal=thermal,
                )
                result_queue.put(("eval_done", cfg.worker_id, version, ev))
                continue

            if tag == "episode":
                _, version, weights_updated, epoch, ep_idx, ep_ticks = cmd
                if weights_updated:
                    unpack_params(shared_weights, trainable_params, device)

                rows = build_episode_rows(
                    ep_ticks,
                    n_channels=cfg.n_channels,
                    max_ticks=cfg.max_ticks,
                    sparse_ids=sparse_ids,
                )
                if rows is None:
                    result_queue.put(("skip", cfg.worker_id, epoch, ep_idx))
                    continue

                if thermal is not None:
                    thermal.check(sync_fn=lambda: torch.cuda.synchronize(device), force=True)

                for p in trainable_params:
                    p.grad = None

                t0 = time.monotonic()
                try:
                    rows_gpu = rows.to(device)
                    hidden = forward_full_model(
                        store,
                        adapters,
                        rows_gpu,
                        use_checkpoint=True,
                        ckpt_dtype=ckpt_dtype,
                        thermal=thermal,
                        thermal_check_slots=cfg.thermal_check_slots,
                    )
                    h_sup = hidden[rows_gpu.supervised]
                    stats = chunked_readout_loss_and_backward(
                        h_sup,
                        rows_gpu.channels[rows_gpu.supervised],
                        rows_gpu.supervised_slots,
                        rows_gpu.targets,
                        readout,
                        lm_head_f16,
                        batch_size=cfg.batch_size,
                        silence_weight=cfg.silence_weight,
                        backward=True,
                    )
                    torch.cuda.synchronize(device)
                except ThermalAbortError as exc:
                    for p in trainable_params:
                        p.grad = None
                    torch.cuda.synchronize(device)
                    torch.cuda.empty_cache()
                    result_queue.put(("thermal_cooldown", cfg.worker_id, str(exc), cfg.thermal_abort_cooldown_s))
                    t_cool0 = time.monotonic()
                    time.sleep(max(5.0, cfg.thermal_abort_cooldown_s))
                    if thermal is not None:
                        while True:
                            t = thermal.temps()
                            junc = t.get("junction", 0.0)
                            edge = t.get("edge", 0.0)
                            if junc <= cfg.thermal_resume_junction and edge <= thermal.resume_edge:
                                break
                            if time.monotonic() - t_cool0 > max(300.0, cfg.thermal_abort_cooldown_s * 5):
                                raise ThermalAbortError(
                                    f"failed to cool below {cfg.thermal_resume_junction}C after {time.monotonic() - t_cool0:.0f}s ({thermal.status_str()})"
                                ) from exc
                            time.sleep(5.0)
                    cool_dt = time.monotonic() - t_cool0
                    t_str = thermal.status_str() if thermal is not None else "n/a"
                    result_queue.put(("thermal_recovered", cfg.worker_id, cool_dt, t_str))
                    continue

                dt = time.monotonic() - t0

                if not math.isfinite(stats["loss"]):
                    raise RuntimeError(f"worker {cfg.worker_id}: non-finite loss {stats['loss']} at ep={ep_idx}")

                pack_grads_to_cpu(trainable_params, shared_grads, device)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                temp_str = thermal.status_str() if thermal is not None else ""

                meta = {
                    "device": cfg.device_str,
                    "epoch": epoch,
                    "ep": ep_idx,
                    "ticks": rows.num_ticks,
                    "rows": int(len(rows.tokens)),
                    "keys": int(len(rows.keys)),
                    "dt_s": dt,
                    "vram_gib": vram_gb,
                    "temp": temp_str,
                }
                result_queue.put(("grad", cfg.worker_id, version, meta, stats))

                if cfg.cooldown_between_eps > 0.0:
                    time.sleep(cfg.cooldown_between_eps)
                continue

            raise ValueError(f"worker {cfg.worker_id}: unknown command {tag!r}")

    except ThermalAbortError as exc:
        print(f"[worker {cfg.worker_id} {cfg.device_str}] THERMAL ABORT: {exc}", flush=True)
        result_queue.put(("thermal_abort", cfg.worker_id, str(exc)))
    except Exception as exc:
        tb = traceback.format_exc()
        print(f"[worker {cfg.worker_id} {cfg.device_str}] ERROR: {exc}\n{tb}", flush=True)
        result_queue.put(("error", cfg.worker_id, f"{exc}\n{tb}"))
    finally:
        if store is not None:
            store.close()
        if reader is not None:
            reader.close()


# ---------------------------------------------------------------------------
# Coordinator main loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Asymmetric 2-GPU Parameter-Server QLoRA trainer")
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--packed-module", type=Path, default=None)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("runs/full_qlora_2gpu"))
    ap.add_argument("--devices", type=str, default="cuda:1,cuda:0", help="Comma-separated GPU devices (first is eval worker)")
    ap.add_argument("--gpu1-vram-fraction", type=float, default=0.78, help="Hard VRAM cap on cuda:1 (protects compositor)")
    ap.add_argument("--gpu0-vram-fraction", type=float, default=0.85, help="Hard VRAM cap on cuda:0 (keeps headroom)")
    ap.add_argument("--gpu1-cache-gib", type=float, default=5.5)
    ap.add_argument("--gpu0-cache-gib", type=float, default=5.5)
    ap.add_argument("--ckpt-dtype", type=str, default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--max-ticks", type=int, default=1024)
    ap.add_argument("--gpu0-max-ticks", type=int, default=None, help="Optional shorter max_ticks cap for cuda:0")
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--eval-max-episodes", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4, help="Number of episode gradients per global AdamW step")
    ap.add_argument("--staleness-decay", type=float, default=0.25, help="Gradient weight 1/(1 + decay*tau) for stale workers")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--silence-weight", type=float, default=0.5)
    ap.add_argument("--sparse-ids", type=str, default=str(DEFAULT_SILENCE_ID))
    ap.add_argument("--lora-layers", type=str, default="18-23")
    ap.add_argument("--lora-sites", type=str, default="wq,wk,wv,wo,gate")
    ap.add_argument("--lora-rank", type=int, default=DEFAULT_LORA_RANK)
    ap.add_argument("--lora-alpha", type=float, default=DEFAULT_LORA_ALPHA)
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--train-channel-emb", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--init-channel-emb-scale", type=float, default=0.05)
    ap.add_argument("--eval-every", type=int, default=32)
    ap.add_argument("--save-every", type=int, default=32)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--thermal-pause-junction", type=float, default=90.0)
    ap.add_argument("--thermal-resume-junction", type=float, default=64.0)
    ap.add_argument("--thermal-abort-junction", type=float, default=98.0)
    ap.add_argument("--thermal-check-slots", type=int, default=1)
    ap.add_argument("--thermal-min-cooldown-s", type=float, default=6.0, help="Minimum cooldown duration for hysteresis")
    ap.add_argument("--thermal-abort-cooldown-s", type=float, default=60.0, help="Cooldown seconds before auto-recovering a thermally aborted worker")
    ap.add_argument("--gpu0-cooldown-s", type=float, default=0.0, help="Optional extra sleep between episodes on cuda:0")
    args = ap.parse_args()

    if not 1 <= args.lora_rank <= MAX_LORA_RANK:
        raise ValueError(f"--lora-rank must be in 1..{MAX_LORA_RANK}, got {args.lora_rank}")

    devices = [d.strip() for d in args.devices.split(",") if d.strip()]
    if not devices:
        raise ValueError("--devices must specify at least one CUDA/ROCm device")

    torch.manual_seed(args.seed)
    n_channels, channels_layout = detect_layout(args.train_jsonl)
    lora_layers = parse_layer_spec(args.lora_layers)
    lora_sites = parse_sites(args.lora_sites)
    sparse_ids = parse_sparse_ids(args.sparse_ids)

    # Canonical CPU model & AdamW optimizer
    adapters = FullBackboneAdapters(
        n_channels=n_channels,
        train_channel_emb=args.train_channel_emb,
        init_channel_emb_scale=args.init_channel_emb_scale,
        seed=args.seed,
        lora_layers=lora_layers,
        lora_sites=lora_sites,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    )
    readout = ImsaReadoutModule(head_rank=args.head_rank, n_channels=n_channels)
    if args.resume is not None:
        readout.load_from_imsa(args.resume)
        adapters.load_from_imsa(args.resume)

    trainable_params = [p for p in list(adapters.parameters()) + list(readout.parameters()) if p.requires_grad]
    n_params = sum(p.numel() for p in trainable_params)
    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay, foreach=True)

    print(
        f"[ps] devices={devices} ckpt={args.ckpt_dtype} grad_accum={args.grad_accum} "
        f"staleness_decay={args.staleness_decay} channels={n_channels} sparse_ids={sorted(sparse_ids)} "
        f"lora_layers={lora_layers} lora_sites={lora_sites} r={args.lora_rank} "
        f"trainable={n_params:,} ({n_params * 4 / 1024**2:.2f} MiB fp32)",
        flush=True,
    )

    # Index episode byte offsets for streaming + deterministic shuffling
    all_offsets = index_jsonl_offsets(args.train_jsonl)
    print(f"[ps] indexed {len(all_offsets):,} episodes from {args.train_jsonl}", flush=True)

    schedule: list[tuple[int, int, int]] = []  # (epoch, ep_idx_in_epoch, byte_offset)
    for epoch in range(1, args.epochs + 1):
        offs = list(all_offsets)
        if args.shuffle:
            rng = random.Random(args.seed + epoch * 1009)
            rng.shuffle(offs)
        if args.max_episodes is not None:
            offs = offs[: args.max_episodes]
        for idx, off in enumerate(offs, start=1):
            schedule.append((epoch, idx, off))
    sched_pos = 0
    total_scheduled = len(schedule)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    best_imsa = args.work_dir / "best.imsa"
    latest_imsa = args.work_dir / "latest.imsa"
    metrics_log = args.work_dir / "metrics.jsonl"

    ctx = mp.get_context("spawn")
    result_queue: mp.Queue = ctx.Queue()
    cmd_queues: dict[int, mp.Queue] = {}
    shared_weights: dict[int, torch.Tensor] = {}
    shared_grads: dict[int, torch.Tensor] = {}
    procs: dict[int, mp.Process] = {}
    worker_ver: dict[int, int] = {}
    worker_ep_counts: dict[int, int] = {}
    worker_ticks: dict[int, int] = {}
    active_workers: set[int] = set()

    for wid, dev_str in enumerate(devices):
        dev_idx = torch.device(dev_str).index or 0
        is_gpu0 = dev_idx == 0
        vram_frac = args.gpu0_vram_fraction if is_gpu0 else args.gpu1_vram_fraction
        cache_gib = args.gpu0_cache_gib if is_gpu0 else args.gpu1_cache_gib
        w_max_ticks = args.gpu0_max_ticks if (is_gpu0 and args.gpu0_max_ticks is not None) else args.max_ticks
        cooldown_s = args.gpu0_cooldown_s if is_gpu0 else 0.0

        sw = torch.empty(n_params, dtype=torch.float32).share_memory_()
        sg = torch.empty(n_params, dtype=torch.float32).share_memory_()
        pack_params(trainable_params, sw)
        cq = ctx.Queue()

        cfg = WorkerConfig(
            worker_id=wid,
            device_str=dev_str,
            model_path=str(args.model),
            packed_module=str(args.packed_module) if args.packed_module else None,
            eval_jsonl=str(args.eval_jsonl) if args.eval_jsonl else None,
            cache_gib=cache_gib,
            vram_fraction=vram_frac,
            max_ticks=w_max_ticks,
            eval_max_episodes=args.eval_max_episodes,
            batch_size=args.batch_size,
            silence_weight=args.silence_weight,
            n_channels=n_channels,
            sparse_ids=tuple(sorted(sparse_ids)),
            lora_layers=tuple(lora_layers),
            lora_sites=tuple(lora_sites),
            lora_rank=args.lora_rank,
            lora_alpha=args.lora_alpha,
            head_rank=args.head_rank,
            train_channel_emb=args.train_channel_emb,
            init_channel_emb_scale=args.init_channel_emb_scale,
            ckpt_dtype_str=args.ckpt_dtype,
            seed=args.seed,
            thermal_pause_junction=args.thermal_pause_junction,
            thermal_resume_junction=args.thermal_resume_junction,
            thermal_abort_junction=args.thermal_abort_junction,
            thermal_check_slots=args.thermal_check_slots,
            thermal_min_cooldown_s=args.thermal_min_cooldown_s,
            thermal_abort_cooldown_s=args.thermal_abort_cooldown_s,
            cooldown_between_eps=cooldown_s,
            expected_n_params=n_params,
        )
        p = ctx.Process(target=worker_main, args=(cfg, cq, result_queue, sw, sg), daemon=False)
        p.start()

        cmd_queues[wid] = cq
        shared_weights[wid] = sw
        shared_grads[wid] = sg
        procs[wid] = p
        worker_ver[wid] = 0
        worker_ep_counts[wid] = 0
        worker_ticks[wid] = 0
        active_workers.add(wid)

    eval_worker_id = 0  # First listed device (default cuda:1)
    pending_eval = False
    eval_in_flight = False
    stop_requested = False

    def _handle_sig(signum, _frame):
        nonlocal stop_requested
        print(f"\n[ps] received signal {signum}; draining in-flight episodes and saving checkpoint...", flush=True)
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_sig)
    signal.signal(signal.SIGTERM, _handle_sig)

    accum_grad_buf = torch.zeros(n_params, dtype=torch.float32)
    accum_count = 0
    accum_weight = 0.0
    accum_loss_sum = 0.0
    accum_ce_sum = 0.0
    accum_acc_sum = 0.0
    accum_act_sum = 0.0
    accum_sil_sum = 0.0
    accum_ticks = 0
    accum_staleness_max = 0
    accum_workers_str: list[str] = []

    global_step = 0
    best_loss = float("inf")
    total_ticks = 0
    total_eps = 0
    t_start = time.monotonic()
    t_last_step = t_start

    train_fh = args.train_jsonl.open("rb")

    def _dispatch_next(wid: int) -> None:
        nonlocal sched_pos, pending_eval, eval_in_flight
        if wid not in active_workers:
            return
        if stop_requested:
            cmd_queues[wid].put(("stop",))
            active_workers.discard(wid)
            return

        # Dispatch evaluation to designated eval worker when due
        if pending_eval and not eval_in_flight and (wid == eval_worker_id or eval_worker_id not in active_workers):
            updated = worker_ver[wid] != global_step
            if updated:
                pack_params(trainable_params, shared_weights[wid])
                worker_ver[wid] = global_step
            pending_eval = False
            eval_in_flight = True
            cmd_queues[wid].put(("eval", global_step, updated))
            return

        if sched_pos >= total_scheduled:
            cmd_queues[wid].put(("stop",))
            active_workers.discard(wid)
            return

        epoch, ep_idx, off = schedule[sched_pos]
        sched_pos += 1
        ep = read_jsonl_at(train_fh, off)
        updated = worker_ver[wid] != global_step
        if updated:
            pack_params(trainable_params, shared_weights[wid])
            worker_ver[wid] = global_step
        cmd_queues[wid].put(("episode", global_step, updated, epoch, ep_idx, ep.get("ticks") or []))

    try:
        while active_workers:
            msg = result_queue.get()
            tag = msg[0]

            if tag == "ready":
                _, wid, dev_str = msg
                print(f"[ps] worker {wid} ({dev_str}) ready", flush=True)
                _dispatch_next(wid)
                continue

            if tag == "skip":
                _, wid, _epoch, _ep_idx = msg
                _dispatch_next(wid)
                continue

            if tag == "thermal_cooldown":
                _, wid, reason, cool_s = msg
                print(
                    f"[ps] WARNING: worker {wid} ({devices[wid]}) hit thermal ceiling ({reason}); "
                    f"cooling down for >={cool_s:.0f}s before auto-recovery",
                    flush=True,
                )
                continue

            if tag == "thermal_recovered":
                _, wid, cool_dt, temp_str = msg
                print(
                    f"[ps] worker {wid} ({devices[wid]}) RECOVERED after {cool_dt:.1f}s cooldown ({temp_str}); resuming",
                    flush=True,
                )
                _dispatch_next(wid)
                continue

            if tag == "thermal_abort":
                _, wid, reason = msg
                print(f"[ps] WARNING: worker {wid} ({devices[wid]}) exited due to thermal abort: {reason}", flush=True)
                active_workers.discard(wid)
                if not active_workers:
                    print("[ps] all workers stopped; saving checkpoint and exiting", flush=True)
                continue

            if tag == "error":
                _, wid, err_msg = msg
                print(f"[ps] FATAL: worker {wid} ({devices[wid]}) failed:\n{err_msg}", flush=True)
                active_workers.discard(wid)
                stop_requested = True
                for other_wid in list(active_workers):
                    cmd_queues[other_wid].put(("stop",))
                    active_workers.discard(other_wid)
                raise RuntimeError(f"worker {wid} failed")

            if tag == "eval_done":
                _, wid, ev_step, ev = msg
                eval_in_flight = False
                print(
                    f"[eval step {ev_step} on {devices[wid]}] loss={ev['eval_loss']:.4f} "
                    f"ce={ev['eval_ce']:.4f} acc={ev['eval_acc']*100:.1f}% "
                    f"act={ev['eval_act_acc']*100:.1f}% sil={ev['eval_sil_acc']*100:.1f}% "
                    f"({int(ev['eval_episodes'])} eps)",
                    flush=True,
                )
                if ev["eval_loss"] < best_loss:
                    best_loss = ev["eval_loss"]
                    export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)
                _dispatch_next(wid)
                continue

            if tag == "grad":
                _, wid, grad_ver, meta, stats = msg
                tau = max(0, global_step - grad_ver)
                w = 1.0 / (1.0 + args.staleness_decay * tau)

                accum_grad_buf.add_(shared_grads[wid], alpha=w)
                accum_count += 1
                accum_weight += w
                accum_loss_sum += stats["loss"]
                accum_ce_sum += stats["ce"]
                accum_acc_sum += stats["acc"]
                accum_act_sum += stats["act_acc"]
                accum_sil_sum += stats["sil_acc"]
                accum_ticks += meta["ticks"]
                accum_staleness_max = max(accum_staleness_max, tau)
                accum_workers_str.append(
                    f"w{wid}({meta['device']}:t={meta['ticks']},dt={meta['dt_s']:.1f}s,tau={tau}"
                    + (f",{meta['temp']}" if meta["temp"] else "")
                    + ")"
                )

                worker_ep_counts[wid] += 1
                worker_ticks[wid] += meta["ticks"]
                total_eps += 1
                total_ticks += meta["ticks"]

                if accum_count >= args.grad_accum:
                    t_opt0 = time.monotonic()
                    accum_grad_buf.div_(max(accum_weight, 1e-8))
                    assign_flat_grads(accum_grad_buf, trainable_params)

                    ch_gn = (
                        float(adapters.channel_embedding.grad.norm().item())
                        if adapters.channel_embedding.grad is not None
                        else 0.0
                    )
                    head_gn = (
                        float(readout.head_w2.grad.norm().item())
                        if readout.head_w2 is not None and readout.head_w2.grad is not None
                        else 0.0
                    )

                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum_grad_buf.zero_()
                    opt_ms = (time.monotonic() - t_opt0) * 1000.0

                    global_step += 1
                    now = time.monotonic()
                    step_dt = now - t_last_step
                    t_last_step = now
                    wall = now - t_start
                    avg_tps = total_ticks / max(wall, 1e-6)
                    step_tps = accum_ticks / max(step_dt, 1e-6)

                    m_loss = accum_loss_sum / accum_count
                    m_ce = accum_ce_sum / accum_count
                    m_acc = accum_acc_sum / accum_count
                    m_act = accum_act_sum / accum_count
                    m_sil = accum_sil_sum / accum_count

                    print(
                        f"[step {global_step} eps={total_eps}/{total_scheduled} ticks={accum_ticks}] "
                        f"loss={m_loss:.4f} ce={m_ce:.4f} acc={m_acc*100:.1f}% "
                        f"act={m_act*100:.1f}% sil={m_sil*100:.1f}% | "
                        f"{step_dt:.1f}s ({step_tps:.1f} tps, avg={avg_tps:.1f} tps) opt={opt_ms:.1f}ms "
                        f"max_tau={accum_staleness_max} gn=(ch={ch_gn:.3e},head={head_gn:.3e}) | "
                        + " ".join(accum_workers_str),
                        flush=True,
                    )

                    rec = {
                        "step": global_step,
                        "total_eps": total_eps,
                        "step_ticks": accum_ticks,
                        "total_ticks": total_ticks,
                        "loss": m_loss,
                        "ce": m_ce,
                        "acc": m_acc,
                        "act_acc": m_act,
                        "sil_acc": m_sil,
                        "step_dt_s": step_dt,
                        "step_tps": step_tps,
                        "avg_tps": avg_tps,
                        "opt_ms": opt_ms,
                        "max_staleness": accum_staleness_max,
                        "ch_emb_grad_norm": ch_gn,
                        "head_grad_norm": head_gn,
                        "worker_eps": dict(worker_ep_counts),
                        "worker_ticks": dict(worker_ticks),
                    }
                    with metrics_log.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")

                    if m_loss < best_loss and args.eval_jsonl is None:
                        best_loss = m_loss
                        export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)

                    if args.save_every > 0 and global_step % args.save_every == 0:
                        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)

                    if args.eval_jsonl is not None and args.eval_every > 0 and global_step % args.eval_every == 0:
                        pending_eval = True

                    accum_count = 0
                    accum_weight = 0.0
                    accum_loss_sum = 0.0
                    accum_ce_sum = 0.0
                    accum_acc_sum = 0.0
                    accum_act_sum = 0.0
                    accum_sil_sum = 0.0
                    accum_ticks = 0
                    accum_staleness_max = 0
                    accum_workers_str.clear()

                _dispatch_next(wid)
                continue

        # Flush any partial remaining gradient accumulation on clean completion
        if accum_count > 0 and not stop_requested:
            accum_grad_buf.div_(max(accum_weight, 1e-8))
            assign_flat_grads(accum_grad_buf, trainable_params)
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            global_step += 1

        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
        if not best_imsa.exists():
            export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)

        wall = time.monotonic() - t_start
        per_w = ", ".join(
            f"w{wid}({devices[wid]}): {worker_ep_counts[wid]} eps / {worker_ticks[wid]} ticks"
            for wid in range(len(devices))
        )
        print(
            f"[done] steps={global_step} eps={total_eps} total_ticks={total_ticks} "
            f"wall={wall:.1f}s avg_tps={total_ticks / max(wall, 1e-6):.1f} | {per_w}",
            flush=True,
        )
    finally:
        train_fh.close()
        for wid, p in procs.items():
            p.join(timeout=30)
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)


if __name__ == "__main__":
    main()

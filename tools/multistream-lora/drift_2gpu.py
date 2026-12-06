#!/usr/bin/env python3
"""Multi-Track Drifting 2-GPU Orchestrator for Inkspren `.imsa` LoRA training.

Runs BOTH local AMD GPUs concurrently at full utilization in a producer-consumer
pipeline:
  - GPU 1 (RX 9070 XT, gfx1201): runs `inkspren multistream` at full native IQ3
    ROCm speed, dumping rolling episode shards (`.msfeat` for Stage 1 readout or
    `.mscut` for Stage 2 joint Layer-23 backbone LoRA + readout).
  - GPU 0 (RX 6900 XT, gfx1030): keeps Layer-23 (128 FP16 experts) + `lm_head`
    permanently resident in VRAM (~2.8 GiB) and continuously trains on each
    completed shard as GPU 1 produces the next one, with `ThermalGuard`
    babysitting the 6900 XT's edge/junction temperatures so it never trips its
    thermal self-protection.

Usage:
  # Stage 1 (fast readout + gated head):
  .venv-rocm/bin/python tools/multistream-lora/drift_2gpu.py \
    --mode stage1 \
    --train-jsonl data/multistream/rendered/corpus_v2/train.jsonl \
    --eval-jsonl data/multistream/eval/held_out_eval_v1_native/train.jsonl \
    --work-dir data/multistream/runs/drift_stage1

  # Stage 2 (joint Layer-23 backbone LoRA + readout):
  .venv-rocm/bin/python tools/multistream-lora/drift_2gpu.py \
    --mode stage2 \
    --train-jsonl data/multistream/rendered/corpus_v2/train.jsonl \
    --eval-jsonl data/multistream/eval/held_out_eval_v1_native/train.jsonl \
    --work-dir data/multistream/runs/drift_stage2 \
    --resume data/multistream/runs/drift_stage1/best.imsa
"""

from __future__ import annotations

import argparse
import json
import queue
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from thermal_guard import ThermalAbortError, ThermalGuard
from train_coda_lora_gpu import (
    E,
    PassLora,
    ResidentLayer23,
    WO_IN,
    export_unified_imsa,
)
from train_imsa_gpu import (
    DEFAULT_IQ3_GGUF,
    DEFAULT_SILENCE_ID,
    ImsaReadoutModule,
    MemmapShardSet,
    evaluate as eval_stage1,
    export_imsa_v1,
    load_lm_head_fp16,
    make_orthogonal_channel_embedding,
    weighted_ce_loss,
)

DEFAULT_INKSPREN_BIN = Path("/home/orual/Projects/erisinky/target/release/inkspren")
MSCT_MAGIC = b"MSCT0001"


def read_mscut_episodes(path: Path) -> list[dict]:
    """Load a `.mscut` (`MSCT0001`) binary shard into per-episode contiguous arrays."""
    with path.open("rb") as f:
        magic = f.read(8)
        if magic != MSCT_MAGIC:
            raise ValueError(f"{path}: bad magic {magic!r}")
        layer, n_bank, n_eps, n_rows = struct.unpack("<IIII", f.read(16))
        if n_rows == 0 or n_bank == 0:
            return []
        row_dtype = np.dtype(
            [
                ("ep_idx", "<u4"),
                ("tick", "<u4"),
                ("channel", "u1"),
                ("slot", "u1"),
                ("supervised", "u1"),
                ("reserved", "u1"),
                ("target", "<u4"),
                ("n_bank", "<u4"),
                ("reserved2", "<u4"),
                ("input_wo", "<f2", (WO_IN,)),
                ("raw_wo", "<f2", (E,)),
                ("attention_residual", "<f2", (E,)),
                ("bank", "<f2", (n_bank, E)),
            ]
        )
    arr = np.memmap(path, mode="r", dtype=row_dtype, offset=24, shape=(n_rows,))
    episodes: list[dict] = []
    # Group contiguous rows by ep_idx and compute exact per-channel conv4 `prev` lag indices!
    ep_ids = np.array(arr["ep_idx"], copy=False)
    boundaries = np.flatnonzero(np.diff(ep_ids) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n_rows]))
    for s, e in zip(starts, ends):
        sl = arr[s:e]
        m = len(sl)
        chs = np.array(sl["channel"], dtype=np.int64, copy=True)
        # Reconstruct channel-local 3-tap history indices matching rows.py::conv4.
        hist: list[list[int]] = [[] for _ in range(32)]
        prev = np.full((m, 3), m, dtype=np.int64)
        for i, c in enumerate(chs):
            before = hist[c][-3:]
            if before:
                prev[i, 3 - len(before) :] = before
            hist[c].append(i)
        sup = np.array(sl["supervised"], dtype=bool, copy=True)
        if not sup.any():
            continue
        episodes.append(
            {
                "input_wo": np.array(sl["input_wo"], dtype=np.float32, copy=True),
                "raw_wo": np.array(sl["raw_wo"], dtype=np.float32, copy=True),
                "attention_residual": np.array(sl["attention_residual"], dtype=np.float32, copy=True),
                "bank": np.array(sl["bank"], dtype=np.float32, copy=True),  # [M, n_bank, E]
                "channel": chs,
                "slot": np.array(sl["slot"], dtype=np.int64, copy=True),
                "supervised": sup,
                "target": np.array(sl["target"], dtype=np.int64, copy=True),
                "prev": prev,
            }
        )
    return episodes


class ResidentGpu1Daemon:
    """Keeps Inkling IQ3 permanently resident on GPU 1 across all shards & passes."""

    def __init__(
        self,
        inkspren_bin: Path,
        model_path: Path,
        *,
        gpu1_device: int,
        max_kv: int,
        init_adapter: Path | None = None,
        layout_path: Path | None = None,
    ) -> None:
        cmd = [
            str(inkspren_bin),
            "multistream",
            "--model",
            str(model_path),
            "--device",
            str(gpu1_device),
            "--max-kv",
            str(max_kv),
            "--dump-daemon",
        ]
        if init_adapter is not None and init_adapter.exists():
            cmd.extend(["--adapter", str(init_adapter)])
        else:
            cmd.append("--base")
            if layout_path is not None:
                cmd.extend(["--layout", str(layout_path)])
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            raise RuntimeError(f"inkspren --dump-daemon exited before ready (rc={self._proc.poll()})")
        ready = json.loads(ready_line)
        if not ready.get("ready"):
            raise RuntimeError(f"unexpected daemon startup banner: {ready}")
        self._last_adapter_mtime: float = 0.0
        print(f"[drift] GPU1 resident daemon READY on device:{gpu1_device} (model loaded ONCE)", flush=True)

    def _call(self, payload: dict) -> dict:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError(f"inkspren --dump-daemon exited unexpectedly (rc={self._proc.poll()})")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"daemon error on {payload.get('cmd')}: {resp.get('error')}")
        return resp

    def maybe_swap_adapter(self, adapter_path: Path | None) -> None:
        if adapter_path is None or not adapter_path.exists():
            return
        mtime = adapter_path.stat().st_mtime
        if mtime <= self._last_adapter_mtime:
            return
        self._call({"cmd": "swap_adapter", "path": str(adapter_path)})
        self._last_adapter_mtime = mtime

    def dump(self, script_path: Path, out_path: Path, *, mode: str, max_ticks: int) -> None:
        tmp_out = out_path.with_suffix(out_path.suffix + ".tmp")
        cmd = "dump_features" if mode == "stage1" else "dump_lora_cut"
        self._call(
            {
                "cmd": cmd,
                "script": str(script_path),
                "out": str(tmp_out),
                "max_ticks": int(max_ticks),
            }
        )
        if tmp_out.exists():
            tmp_out.replace(out_path)

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                self._call({"cmd": "quit"})
            except Exception:
                self._proc.terminate()
            self._proc.wait(timeout=10)


def split_jsonl_chunks(src: Path, dst_dir: Path, episodes_per_shard: int, max_shards: int = 0) -> list[Path]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    buf: list[str] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            buf.append(line)
            if len(buf) >= episodes_per_shard:
                p = dst_dir / f"ep_chunk_{len(shards):04d}.jsonl"
                p.write_text("".join(buf), encoding="utf-8")
                shards.append(p)
                buf.clear()
                if max_shards and len(shards) >= max_shards:
                    break
    if buf and (not max_shards or len(shards) < max_shards):
        p = dst_dir / f"ep_chunk_{len(shards):04d}.jsonl"
        p.write_text("".join(buf), encoding="utf-8")
        shards.append(p)
    return shards


@torch.no_grad()
def eval_stage2(
    eps: list[dict],
    layer23: ResidentLayer23,
    wo_lora: PassLora,
    readout: ImsaReadoutModule,
    lm_head: torch.Tensor,
    device: torch.device,
    batch_size: int,
    silence_weight: float,
    thermal: ThermalGuard | None = None,
) -> dict:
    """Evaluate Stage 2 (Layer-23 wo LoRA + readout) on cached `.mscut` episodes."""
    readout.eval()
    wo_lora.eval()
    loss_sum = 0.0
    total_rows = 0
    sil_ok = sil_tot = 0
    tok_ok = tok_tot = 0
    ch_ok = {3: 0, 4: 0, 5: 0, 6: 0}
    ch_tot = {3: 0, 4: 0, 5: 0, 6: 0}

    for ep in eps:
        in_wo = torch.from_numpy(ep["input_wo"]).to(device, non_blocking=True)
        raw_wo = torch.from_numpy(ep["raw_wo"]).to(device, non_blocking=True)
        attn_res = torch.from_numpy(ep["attention_residual"]).to(device, non_blocking=True)
        bank = list(torch.from_numpy(ep["bank"]).to(device, non_blocking=True).unbind(dim=1))
        prev = torch.from_numpy(ep["prev"]).to(device, non_blocking=True)
        sup = torch.from_numpy(ep["supervised"]).to(device, non_blocking=True)
        chs = torch.from_numpy(ep["channel"]).to(device, non_blocking=True)[sup]
        slots = torch.from_numpy(ep["slot"]).to(device, non_blocking=True)[sup]
        tgts = torch.from_numpy(ep["target"]).to(device, non_blocking=True)[sup]
        if len(tgts) == 0:
            continue
        h_all = layer23.forward_from_wo(raw_wo + wo_lora(in_wo), attn_res, bank, prev)
        h_sup = h_all[sup]
        for i in range(0, len(tgts), batch_size):
            j = min(len(tgts), i + batch_size)
            logits = readout.forward_logits(h_sup[i:j], chs[i:j], slots[i:j], lm_head)
            loss = weighted_ce_loss(logits, tgts[i:j], silence_weight)
            n = j - i
            loss_sum += float(loss.item()) * n
            total_rows += n
            preds = logits.argmax(dim=-1)
            t_sub = tgts[i:j]
            c_sub = chs[i:j]
            is_sil = t_sub == DEFAULT_SILENCE_ID
            sil_tot += int(is_sil.sum().item())
            sil_ok += int(((preds == t_sub) & is_sil).sum().item())
            tok_tot += int((~is_sil).sum().item())
            tok_ok += int(((preds == t_sub) & (~is_sil)).sum().item())
            for ch_id in (3, 4, 5, 6):
                m = c_sub == ch_id
                cnt = int(m.sum().item())
                if cnt:
                    ch_tot[ch_id] += cnt
                    ch_ok[ch_id] += int(((preds == t_sub) & m).sum().item())
        if thermal is not None:
            thermal.check(sync_fn=lambda: torch.cuda.synchronize(device))

    out = {
        "val_loss": loss_sum / max(1, total_rows),
        "sil_acc": sil_ok / max(1, sil_tot),
        "tok_acc": tok_ok / max(1, tok_tot),
        "rows": total_rows,
    }
    for ch_id in (3, 4, 5, 6):
        out[f"ch{ch_id}_acc"] = ch_ok[ch_id] / max(1, ch_tot[ch_id])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Concurrent 2-GPU producer-consumer trainer for Inkspren .imsa")
    ap.add_argument("--mode", choices=("stage1", "stage2"), default="stage2")
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--inkspren-bin", type=Path, default=DEFAULT_INKSPREN_BIN)
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--gpu1-device", type=int, default=1, help="HIP ordinal for RX 9070 XT (producer)")
    ap.add_argument("--gpu0-device", default="cuda:0", help="PyTorch ROCm device for RX 6900 XT (consumer)")
    ap.add_argument("--resume", type=Path, default=None, help="Optional .imsa to warm-start")
    ap.add_argument("--episodes-per-shard", type=int, default=16)
    ap.add_argument("--max-shards", type=int, default=0, help="0 = all shards in train-jsonl")
    ap.add_argument("--max-kv", type=int, default=8192)
    ap.add_argument("--max-ticks", type=int, default=512)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lora-alpha", type=float, default=64.0)
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--epochs-per-shard", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--silence-weight", type=float, default=0.5)
    ap.add_argument("--init-channel-emb-scale", type=float, default=0.05)
    ap.add_argument("--keep-shards", action="store_true", help="Do not delete consumed train shards")
    ap.add_argument("--max-queued-shards", type=int, default=2)
    ap.add_argument("--eval-every-shards", type=int, default=2, help="Run frozen held-out eval every N shards (0=off)")
    ap.add_argument("--eval-max-ticks", type=int, default=256, help="Max ticks per held-out eval episode")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = args.work_dir / "chunks"
    shards_dir = args.work_dir / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    ep_chunks = split_jsonl_chunks(args.train_jsonl, chunks_dir, args.episodes_per_shard, args.max_shards)
    print(f"[drift] prepared {len(ep_chunks)} rolling episode chunks ({args.episodes_per_shard} eps/shard)", flush=True)

    # Auto-detect 7ch vs 8ch (privileged system_input at ch7) from first episode's inputs width.
    n_channels = 7
    layout_path: Path | None = None
    channels_layout: list[dict] | None = None
    with ep_chunks[0].open("r", encoding="utf-8") as _f:
        _first_ep = json.loads(_f.readline())
        _n_in = len(_first_ep["ticks"][0]["inputs"]) if _first_ep.get("ticks") else 3
        if _n_in == 4:
            layout_path = Path(__file__).resolve().parent.parent / "multistream-data" / "layout_8ch.json"
            channels_layout = json.loads(layout_path.read_text(encoding="utf-8"))
            n_channels = len(channels_layout)
            print(f"[drift] detected 8-channel layout ({layout_path.name}: 4 inputs incl. system_input@ch7, 4 outputs)", flush=True)

    device = torch.device(args.gpu0_device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.set_per_process_memory_fraction(0.85, device)
    thermal = ThermalGuard(card="card1")
    print(f"[drift] GPU0 consumer={device} ({torch.cuda.get_device_name(device)}) | {thermal.status_str()}", flush=True)
    print(f"[drift] GPU1 producer=device:{args.gpu1_device} ({args.inkspren_bin.name}, mode={args.mode})", flush=True)

    lm_head = load_lm_head_fp16(args.model, device)
    layer23 = ResidentLayer23(args.model, device) if args.mode == "stage2" else None
    readout = ImsaReadoutModule(head_rank=args.head_rank, n_channels=n_channels).to(device)
    wo_lora = PassLora(WO_IN, E, rank=args.lora_rank, alpha=args.lora_alpha).to(device) if args.mode == "stage2" else None

    ch_emb = readout.load_from_imsa(args.resume) if args.resume else None
    if ch_emb is None and args.init_channel_emb_scale > 0:
        ch_emb = make_orthogonal_channel_embedding(args.init_channel_emb_scale, args.seed, n_channels=n_channels)

    params = list(readout.parameters()) + (list(wo_lora.parameters()) if wo_lora is not None else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-2)

    latest_imsa = args.work_dir / "latest.imsa"
    best_imsa = args.work_dir / "best.imsa"
    eval_log_path = args.work_dir / "eval_log.jsonl"
    ext = ".msfeat" if args.mode == "stage1" else ".mscut"
    eval_shard_path = (args.work_dir / f"eval_heldout{ext}") if args.eval_jsonl is not None else None
    eval_ready = threading.Event()

    # Producer thread: runs GPU 1 (`inkspren`) ahead of GPU 0!
    q: queue.Queue[Path | None] = queue.Queue(maxsize=args.max_queued_shards)
    producer_err: list[BaseException] = []

    def producer() -> None:
        daemon: ResidentGpu1Daemon | None = None
        try:
            daemon = ResidentGpu1Daemon(
                args.inkspren_bin,
                args.model,
                gpu1_device=args.gpu1_device,
                max_kv=args.max_kv,
                init_adapter=args.resume,
                layout_path=layout_path,
            )
            if eval_shard_path is not None and args.eval_jsonl is not None:
                if not eval_shard_path.exists():
                    t_ev = time.monotonic()
                    print(f"[drift/gpu1] tapping frozen held-out eval -> {eval_shard_path.name} ...", flush=True)
                    daemon.dump(
                        args.eval_jsonl,
                        eval_shard_path,
                        mode=args.mode,
                        max_ticks=args.eval_max_ticks,
                    )
                    print(f"[drift/gpu1] held-out eval tapped in {time.monotonic() - t_ev:.1f}s", flush=True)
                eval_ready.set()
            for idx, chunk_path in enumerate(ep_chunks):
                out_shard = shards_dir / f"shard_{idx:04d}{ext}"
                if idx > 0 and latest_imsa.exists():
                    daemon.maybe_swap_adapter(latest_imsa)
                daemon.dump(
                    chunk_path,
                    out_shard,
                    mode=args.mode,
                    max_ticks=args.max_ticks,
                )
                q.put(out_shard)
        except BaseException as exc:
            producer_err.append(exc)
            eval_ready.set()
        finally:
            if daemon is not None:
                daemon.close()
            q.put(None)

    t_prod = threading.Thread(target=producer, daemon=True)
    t_prod.start()

    shard_idx = 0
    best_metric = float("inf")
    t_all = time.monotonic()
    cached_eval_stage1: MemmapShardSet | None = None
    cached_eval_stage2: list[dict] | None = None

    def run_heldout_eval(step_label: int) -> dict | None:
        nonlocal cached_eval_stage1, cached_eval_stage2, best_metric
        if eval_shard_path is None or args.eval_every_shards <= 0:
            return None
        eval_ready.wait()
        if producer_err or not eval_shard_path.exists():
            return None
        t_ev = time.monotonic()
        if args.mode == "stage1":
            if cached_eval_stage1 is None:
                cached_eval_stage1 = MemmapShardSet([eval_shard_path])
            m = eval_stage1(readout, lm_head, cached_eval_stage1, device, args.batch_size, args.silence_weight)
            val_loss = float(m["loss"])
            metrics = {
                "shard": step_label,
                "val_loss": val_loss,
                "sil_acc": float(m["sil_acc"]),
                "tok_acc": float(m["tok_acc"]),
                "ch3_acc": float(m.get("ch3_acc", 0.0)),
                "ch4_acc": float(m.get("ch4_acc", 0.0)),
                "ch5_acc": float(m.get("ch5_acc", 0.0)),
                "ch6_acc": float(m.get("ch6_acc", 0.0)),
                "eval_s": round(time.monotonic() - t_ev, 2),
            }
        else:
            assert layer23 is not None and wo_lora is not None
            if cached_eval_stage2 is None:
                cached_eval_stage2 = read_mscut_episodes(eval_shard_path)
            m = eval_stage2(
                cached_eval_stage2, layer23, wo_lora, readout, lm_head,
                device, args.batch_size, args.silence_weight, thermal=thermal,
            )
            val_loss = float(m["val_loss"])
            metrics = {"shard": step_label, **m, "eval_s": round(time.monotonic() - t_ev, 2)}

        improved = val_loss < best_metric
        if improved:
            best_metric = val_loss
            if args.mode == "stage1":
                export_imsa_v1(readout, best_imsa, native_framing=True, channel_embedding=ch_emb, channels_layout=channels_layout)
            else:
                assert wo_lora is not None
                export_unified_imsa(readout, wo_lora, best_imsa, layer=23, pass_index=0, channel_embedding=ch_emb, channels_layout=channels_layout)
        with eval_log_path.open("a", encoding="utf-8") as ef:
            ef.write(json.dumps(metrics) + "\n")
        star = " *BEST*" if improved else ""
        print(
            f"[eval@shard {step_label}] val_loss={val_loss:.4f} sil={metrics['sil_acc']:.3f} "
            f"tok={metrics['tok_acc']:.3f} ch3={metrics['ch3_acc']:.3f} ch4={metrics['ch4_acc']:.3f} "
            f"ch5={metrics['ch5_acc']:.3f} ch6={metrics['ch6_acc']:.3f} ({metrics['eval_s']:.1f}s){star}",
            flush=True,
        )
        return metrics

    try:
        if eval_shard_path is not None and args.eval_every_shards > 0:
            run_heldout_eval(0)
        while True:
            shard_path = q.get()
            if shard_path is None:
                break
            shard_idx += 1
            t_s = time.monotonic()

            if args.mode == "stage1":
                ds = MemmapShardSet([shard_path])
                readout.train()
                rng = np.random.RandomState(args.seed + shard_idx)
                losses = []
                for _ in range(args.epochs_per_shard):
                    order = rng.permutation(len(ds))
                    for i in range(0, len(order), args.batch_size):
                        h, ch, sl, tgt = ds.fetch_batch(order[i : i + args.batch_size], device)
                        opt.zero_grad(set_to_none=True)
                        logits = readout.forward_logits(h, ch, sl, lm_head)
                        loss = weighted_ce_loss(logits, tgt, args.silence_weight)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        losses.append(float(loss.item()))
                        thermal.check(sync_fn=lambda: torch.cuda.synchronize(device))
                mean_loss = float(np.mean(losses)) if losses else 0.0
                export_imsa_v1(readout, latest_imsa, native_framing=True, channel_embedding=ch_emb, channels_layout=channels_layout)
                if eval_shard_path is None and mean_loss < best_metric:
                    best_metric = mean_loss
                    export_imsa_v1(readout, best_imsa, native_framing=True, channel_embedding=ch_emb, channels_layout=channels_layout)
            else:
                assert layer23 is not None and wo_lora is not None
                eps = read_mscut_episodes(shard_path)
                readout.train()
                wo_lora.train()
                losses = []
                for _ in range(args.epochs_per_shard):
                    for ep in eps:
                        in_wo = torch.from_numpy(ep["input_wo"]).to(device, non_blocking=True)
                        raw_wo = torch.from_numpy(ep["raw_wo"]).to(device, non_blocking=True)
                        attn_res = torch.from_numpy(ep["attention_residual"]).to(device, non_blocking=True)
                        bank_t = torch.from_numpy(ep["bank"]).to(device, non_blocking=True)
                        bank = list(bank_t.unbind(dim=1))
                        prev = torch.from_numpy(ep["prev"]).to(device, non_blocking=True)
                        sup = torch.from_numpy(ep["supervised"]).to(device, non_blocking=True)
                        chs = torch.from_numpy(ep["channel"]).to(device, non_blocking=True)[sup]
                        slots = torch.from_numpy(ep["slot"]).to(device, non_blocking=True)[sup]
                        tgts = torch.from_numpy(ep["target"]).to(device, non_blocking=True)[sup]

                        opt.zero_grad(set_to_none=True)
                        h_all = layer23.forward_from_wo(raw_wo + wo_lora(in_wo), attn_res, bank, prev)
                        h_sup = h_all[sup]
                        # Decoupled chunked lm_head backward: never retains the Layer-23 graph
                        # across 200k-vocab chunks, keeping GPU 0 VRAM < 4 GiB even at 4096+ ticks!
                        total_sup = len(tgts)
                        ep_loss_val = 0.0
                        grad_h_sup = torch.empty_like(h_sup)
                        for i in range(0, total_sup, args.batch_size):
                            j = min(total_sup, i + args.batch_size)
                            h_chunk = h_sup[i:j].detach().requires_grad_(True)
                            logits = readout.forward_logits(h_chunk, chs[i:j], slots[i:j], lm_head)
                            sub_loss = weighted_ce_loss(logits, tgts[i:j], args.silence_weight)
                            scale = (j - i) / total_sup
                            (sub_loss * scale).backward()
                            assert h_chunk.grad is not None
                            grad_h_sup[i:j] = h_chunk.grad
                            ep_loss_val += float(sub_loss.item()) * scale
                            del logits, sub_loss, h_chunk
                        h_sup.backward(grad_h_sup)
                        del h_all, h_sup, grad_h_sup
                        torch.nn.utils.clip_grad_norm_(params, 1.0)
                        opt.step()
                        losses.append(ep_loss_val)
                        thermal.check(sync_fn=lambda: torch.cuda.synchronize(device))

                mean_loss = float(np.mean(losses)) if losses else 0.0
                export_unified_imsa(readout, wo_lora, latest_imsa, layer=23, pass_index=0, channel_embedding=ch_emb, channels_layout=channels_layout)
                if eval_shard_path is None and mean_loss < best_metric:
                    best_metric = mean_loss
                    export_unified_imsa(readout, wo_lora, best_imsa, layer=23, pass_index=0, channel_embedding=ch_emb, channels_layout=channels_layout)

            print(
                f"[drift] shard {shard_idx}/{len(ep_chunks)} loss={mean_loss:.4f} "
                f"({time.monotonic() - t_s:.2f}s) | {thermal.status_str()}",
                flush=True,
            )
            if (
                eval_shard_path is not None
                and args.eval_every_shards > 0
                and (shard_idx % args.eval_every_shards == 0 or shard_idx == len(ep_chunks))
            ):
                run_heldout_eval(shard_idx)
            if not args.keep_shards:
                shard_path.unlink(missing_ok=True)
    except ThermalAbortError as exc:
        print(f"[drift] THERMAL ABORT: {exc} — latest checkpoint saved at {latest_imsa}", flush=True)
        raise
    finally:
        t_prod.join(timeout=5)
        if producer_err:
            raise producer_err[0]

    print(f"[drift] COMPLETE in {time.monotonic() - t_all:.1f}s -> best={best_imsa}", flush=True)


if __name__ == "__main__":
    main()

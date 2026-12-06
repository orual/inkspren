#!/usr/bin/env python3
"""Fast Inkspren-Cut QLoRA trainer for Coda (L18..23, 6 slots) and Loop2 (Pass2 L6..17 + L18..23, 18 slots).

Consumes BF16 `MSCK0001` shards produced by `inkspren multistream --dump-coda-cut` /
`--dump-loop2-cut` (or streams them live from a persistent resident `inkspren --dump-daemon`
over JSON-RPC on stdin/stdout with zero model reloads).

Preserves all upstream layers (`channel_embedding` + `L0..17` or `L0..5` / Pass 0-1) from
`--resume <imsa>` so every exported `.imsa` remains a complete, unified 24-layer adapter.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from export import (
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    DEFAULT_SILENCE_ID,
    E,
    LOOP_END,
    LOOP_START,
    MAX_LORA_RANK,
    N_PHYS,
)
from suffix import depth, rms
from thermal_guard import ThermalAbortError, ThermalGuard
from train_full_qlora_gpu import (
    BLOCK,
    LOOPCD_ALPHA,
    EpisodeRows,
    FullBackboneAdapters,
    FullGroupedPackedStore,
    FullWeights,
    _run_layer_slot,
    chunked_readout_loss_and_backward,
    detect_layout,
    ensure_packed_module,
    export_full_imsa,
    parse_ckpt_dtype,
    parse_layer_spec,
    parse_sites,
)
from train_imsa_gpu import DEFAULT_IQ3_GGUF, ImsaReadoutModule, VOCAB

MSCK_MAGIC = b"MSCK0001"
CUT_CODA = 0
CUT_LOOP2 = 1


# ---------------------------------------------------------------------------
# MSCK0001 shard reader
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CutEpisode:
    episode_id: str
    cut_kind: int
    n_vecs: int
    rows: EpisodeRows
    state_bf16: torch.Tensor  # [n_rows, n_vecs, E] bfloat16 on CPU


def iter_msck_episodes(path: Path) -> Iterator[CutEpisode]:
    """Stream `CutEpisode`s from a `MSCK0001` binary shard."""
    data = path.read_bytes()
    if len(data) < 24 or data[:8] != MSCK_MAGIC:
        raise ValueError(f"{path}: invalid MSCK0001 magic")
    cut_kind, n_vecs, n_episodes, _total_rows = struct.unpack_from("<IIII", data, 8)
    mv = memoryview(data)
    off = 24

    for _ in range(n_episodes):
        (id_len,) = struct.unpack_from("<I", data, off)
        off += 4
        ep_id = data[off : off + id_len].decode("utf-8", errors="replace")
        off += id_len
        n_ticks, n_rows, n_keys, n_sup = struct.unpack_from("<IIII", data, off)
        off += 16

        def _take_u32(count: int) -> torch.Tensor:
            nonlocal off
            nb = count * 4
            arr = np.frombuffer(mv[off : off + nb], dtype="<u4").copy()
            off += nb
            return torch.from_numpy(arr.astype(np.int64))

        def _take_u8(count: int) -> torch.Tensor:
            nonlocal off
            arr = np.frombuffer(mv[off : off + count], dtype=np.uint8).copy()
            off += count
            return torch.from_numpy(arr.astype(np.int64))

        ticks = _take_u32(n_rows)
        keys = _take_u32(n_keys)
        prev = _take_u32(n_rows * 3).view(n_rows, 3)
        past = _take_u32(n_rows)
        channels = _take_u8(n_rows)
        supervised = _take_u32(n_sup)
        supervised_slots = _take_u8(n_sup)
        targets = _take_u32(n_sup)

        state_elems = n_rows * n_vecs * E
        state_bytes = state_elems * 2
        state_raw = bytearray(mv[off : off + state_bytes])
        off += state_bytes
        state_bf16 = torch.frombuffer(state_raw, dtype=torch.bfloat16).view(n_rows, n_vecs, E)

        rows = EpisodeRows(
            ticks=ticks,
            keys=keys,
            prev=prev,
            past=past,
            channels=channels,
            tokens=torch.empty(0, dtype=torch.long),
            supervised=supervised,
            supervised_slots=supervised_slots,
            targets=targets,
            num_ticks=int(n_ticks),
        )
        yield CutEpisode(
            episode_id=ep_id,
            cut_kind=int(cut_kind),
            n_vecs=int(n_vecs),
            rows=rows,
            state_bf16=state_bf16,
        )


# ---------------------------------------------------------------------------
# Cut-entry forward pass (6 slots for Coda, 18 slots for Loop2)
# ---------------------------------------------------------------------------


def forward_from_state_cut(
    store: FullGroupedPackedStore,
    adapters: FullBackboneAdapters,
    rows: EpisodeRows,
    state_bf16: torch.Tensor,
    cut_kind: int,
    *,
    ch_emb_ref: torch.Tensor | None = None,
    use_checkpoint: bool = True,
    ckpt_dtype: torch.dtype | None = torch.bfloat16,
    thermal: ThermalGuard | None = None,
    thermal_check_slots: int = 2,
) -> torch.Tensor:
    """Run remaining Inkling 2 Mini slots starting from an `inkspren` state cut."""
    slot_counter = 0

    def _maybe_cool() -> None:
        nonlocal slot_counter
        slot_counter += 1
        if thermal is not None and thermal_check_slots > 0 and (slot_counter % thermal_check_slots == 0):
            thermal.check(sync_fn=lambda: torch.cuda.synchronize(store.device), force=True)

    def _run_slot_cast(
        layer: int,
        pass_idx: int,
        c: torch.Tensor,
        b: tuple[torch.Tensor, ...],
        m0: torch.Tensor | None,
        m1: torch.Tensor | None,
    ) -> torch.Tensor:
        if ckpt_dtype is not None:
            c = c.float()
            b = tuple(t.float() for t in b)
            if m0 is not None:
                m0 = m0.float()
            if m1 is not None:
                m1 = m1.float()
        out = _run_layer_slot(store, adapters, rows, layer, pass_idx, c, b, m0, m1)
        return out.to(ckpt_dtype) if ckpt_dtype is not None else out

    def _dispatch(
        layer: int,
        pass_idx: int,
        cur_in: torch.Tensor,
        bank_in: list[torch.Tensor],
        msg: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        _maybe_cool()
        if use_checkpoint and torch.is_grad_enabled():
            n_bank = len(bank_in)
            has_msg = msg is not None

            def _fn(*tensors: torch.Tensor) -> torch.Tensor:
                _maybe_cool()
                c = tensors[0]
                b = tensors[1 : 1 + n_bank]
                m0 = tensors[1 + n_bank] if has_msg else None
                m1 = tensors[2 + n_bank] if has_msg else None
                return _run_slot_cast(layer, pass_idx, c, b, m0, m1)

            args = [cur_in, *bank_in]
            if msg is not None:
                args.extend(msg)
            return grad_checkpoint(_fn, *args, use_reentrant=False)

        m0, m1 = msg if msg is not None else (None, None)
        return _run_slot_cast(layer, pass_idx, cur_in, tuple(bank_in), m0, m1)

    st = state_bf16 if ckpt_dtype is not None else state_bf16.float()

    # Re-inject live `channel_embedding` delta onto `bank[0]` (Layer-0 depth-residual skip
    # highway present in every layer of Loop Pass 2, Coda, and final output_res_query).
    bank0 = st[:, 0]
    if adapters.channel_embedding.requires_grad and ch_emb_ref is not None:
        ch_delta = adapters.channel_embedding[rows.channels] - ch_emb_ref[rows.channels]
        bank0 = (bank0.float() + ch_delta).to(ckpt_dtype) if ckpt_dtype is not None else (bank0 + ch_delta)

    if cut_kind == CUT_CODA:
        if st.shape[1] != 4:
            raise ValueError(f"CodaCut expects 4 vecs/row, got {st.shape[1]}")
        bank: list[torch.Tensor] = [bank0, st[:, 1], st[:, 2]]
        cur = st[:, 3]
    elif cut_kind == CUT_LOOP2:
        if st.shape[1] != 6:
            raise ValueError(f"Loop2Cut expects 6 vecs/row, got {st.shape[1]}")
        bank = [bank0]
        cur = st[:, 1]
        message = (st[:, 2], st[:, 3])
        loopcd_ref = (st[:, 4], st[:, 5])
        # Loop Pass 2: L6..17 (pass_idx=2)
        for layer in range(LOOP_START, LOOP_END):
            next_cur = _dispatch(layer, 2, cur, bank, message)
            if layer % BLOCK == 0:
                bank.append(cur)
            cur = next_cur
        # LoopCD extrapolation before L18
        if ckpt_dtype is not None:
            bank[-1] = (bank[-1].float() + LOOPCD_ALPHA * (bank[-1].float() - loopcd_ref[0].float())).to(ckpt_dtype)
            cur = (cur.float() + LOOPCD_ALPHA * (cur.float() - loopcd_ref[1].float())).to(ckpt_dtype)
        else:
            bank[-1] = bank[-1] + LOOPCD_ALPHA * (bank[-1] - loopcd_ref[0])
            cur = cur + LOOPCD_ALPHA * (cur - loopcd_ref[1])
    else:
        raise ValueError(f"unsupported cut_kind {cut_kind}")

    # Coda: L18..23 (pass_idx=0)
    for layer in range(LOOP_END, N_PHYS):
        next_cur = _dispatch(layer, 0, cur, bank, None)
        if layer % BLOCK == 0:
            bank.append(cur)
        cur = next_cur

    final_inputs = tuple(t.float() for t in (*bank, cur)) if ckpt_dtype is not None else (*bank, cur)
    (final_u,) = depth(final_inputs, store("output_res_query.weight"))
    return rms(final_u, store("output_norm.weight"))


# ---------------------------------------------------------------------------
# Resident inkspren --dump-daemon JSON-RPC client
# ---------------------------------------------------------------------------


class ResidentDumpClient:
    """Keeps `inkspren multistream --dump-daemon` resident on a GPU for zero-reload cuts."""

    def __init__(
        self,
        inkspren_bin: Path,
        model_path: Path,
        device_idx: int,
        adapter_path: Path | None = None,
        layout_path: Path | None = None,
    ) -> None:
        cmd = [
            str(inkspren_bin),
            "--model",
            str(model_path),
            "multistream",
            "--device",
            str(device_idx),
            "--dump-daemon",
        ]
        if adapter_path is not None:
            cmd.extend(["--adapter", str(adapter_path)])
        else:
            cmd.append("--base")
            if layout_path is not None:
                cmd.extend(["--layout", str(layout_path)])
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )
        assert self.proc.stdout is not None and self.proc.stdin is not None
        ready = self.proc.stdout.readline()
        if not ready:
            raise RuntimeError("inkspren --dump-daemon exited before ready")
        info = json.loads(ready)
        if not info.get("ready"):
            raise RuntimeError(f"unexpected daemon handshake: {info}")

    def rpc(self, payload: dict) -> dict:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(json.dumps(payload) + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        if not line:
            raise RuntimeError("inkspren --dump-daemon closed stdout unexpectedly")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"inkspren daemon error: {resp}")
        return resp

    def dump_cut(self, cut_mode: str, script: Path, out: Path, max_ticks: int) -> None:
        cmd = "dump_coda_cut" if cut_mode == "coda" else "dump_loop2_cut"
        self.rpc({"cmd": cmd, "script": str(script), "out": str(out), "max_ticks": int(max_ticks)})

    def swap_adapter(self, adapter_path: Path) -> None:
        self.rpc({"cmd": "swap_adapter", "path": str(adapter_path)})

    def close(self) -> None:
        try:
            self.rpc({"cmd": "quit"})
        except Exception:
            pass
        self.proc.wait(timeout=15)


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Fast Inkspren-Cut QLoRA trainer (coda L18..23 or loop2 Pass2+Coda)")
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--inkspren-bin", type=Path, default=REPO_ROOT / "target/release/inkspren")
    ap.add_argument("--packed-module", type=Path, default=None)
    ap.add_argument("--train-jsonl", type=Path, default=None, help="Stream shards via resident inkspren --dump-daemon")
    ap.add_argument("--msck-files", type=Path, nargs="*", default=None, help="Or train directly on pre-dumped .msck files")
    ap.add_argument("--work-dir", type=Path, default=Path("runs/cut_qlora"))
    ap.add_argument("--cut-mode", type=str, default="coda", choices=("coda", "loop2"))
    ap.add_argument("--device", default="cuda:1", help="PyTorch training GPU")
    ap.add_argument("--dump-device", type=int, default=0, help="GPU index for resident inkspren --dump-daemon")
    ap.add_argument("--vram-fraction", type=float, default=0.78)
    ap.add_argument("--cache-gib", type=float, default=5.0)
    ap.add_argument("--ckpt-dtype", type=str, default="bf16", choices=("bf16", "fp32"))
    ap.add_argument("--max-ticks", type=int, default=4096)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--shard-episodes", type=int, default=16, help="Episodes per streaming daemon shard")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--silence-weight", type=float, default=0.15)
    ap.add_argument("--lora-layers", type=str, default="0-23", help="All layers present in the adapter (upstream layers frozen automatically)")
    ap.add_argument("--lora-sites", type=str, default="wq,wk,wv,wo,gate")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--head-rank", type=int, default=128)
    ap.add_argument("--train-channel-emb", action=argparse.BooleanOptionalAction, default=True, help="Differentiate channel_embedding via the bank[0] depth-residual skip highway")
    ap.add_argument("--save-every", type=int, default=32)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not args.train_jsonl and not args.msck_files:
        raise ValueError("must provide either --train-jsonl (daemon mode) or --msck-files")
    if not 1 <= args.lora_rank <= MAX_LORA_RANK:
        raise ValueError(f"--lora-rank must be in 1..{MAX_LORA_RANK}")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device)
    torch.cuda.reset_peak_memory_stats(device)

    dev_idx = device.index if device.index is not None else 0
    thermal = (
        ThermalGuard(card="card1", pause_junction=90.0, resume_junction=64.0, abort_junction=98.0, check_interval_steps=1, min_cooldown_s=6.0, log_every=20)
        if dev_idx == 0
        else None
    )
    ckpt_dtype = parse_ckpt_dtype(args.ckpt_dtype)
    mod_path = ensure_packed_module(device, args.packed_module)

    if args.train_jsonl is not None:
        n_channels, channels_layout = detect_layout(args.train_jsonl)
    else:
        layout_path = REPO_ROOT / "tools" / "multistream-data" / "layout_8ch.json"
        channels_layout = json.loads(layout_path.read_text(encoding="utf-8"))
        n_channels = len(channels_layout)

    lora_layers = parse_layer_spec(args.lora_layers)
    lora_sites = parse_sites(args.lora_sites)

    reader = FullWeights(args.model)
    store = FullGroupedPackedStore(reader, device, int(args.cache_gib * (1024**3)), mod_path, fused=True, automatic=False)
    lm_head_f16 = store.load_lm_head_fp16(VOCAB)

    adapters = FullBackboneAdapters(
        n_channels=n_channels,
        train_channel_emb=args.train_channel_emb,
        init_channel_emb_scale=0.05,
        seed=args.seed,
        lora_layers=lora_layers,
        lora_sites=lora_sites,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
    ).to(device)
    readout = ImsaReadoutModule(head_rank=args.head_rank, n_channels=n_channels).to(device)
    if args.resume is not None:
        readout.load_from_imsa(args.resume)
        adapters.load_from_imsa(args.resume)

    # Freeze upstream layers not touched by the cut so AdamW only updates active layers
    active_min_layer = LOOP_END if args.cut_mode == "coda" else LOOP_START
    for layer in adapters.lora_layers:
        if layer < active_min_layer:
            for site in adapters.lora_sites:
                mod = adapters.get_lora(layer, site)
                if mod is not None:
                    mod.a.requires_grad_(False)
                    mod.b.requires_grad_(False)

    trainable_params = [p for p in list(adapters.parameters()) + list(readout.parameters()) if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(
        f"[cut-train] mode={args.cut_mode} device={device} ckpt={args.ckpt_dtype} "
        f"active_layers>={active_min_layer} trainable={n_trainable:,} ({n_trainable * 4 / 1024**2:.2f} MiB fp32)",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    latest_imsa = args.work_dir / "latest.imsa"
    best_imsa = args.work_dir / "best.imsa"
    metrics_log = args.work_dir / "metrics.jsonl"

    daemon: ResidentDumpClient | None = None
    global_step = 0
    total_ticks = 0
    total_eps = 0
    best_loss = float("inf")
    t_start = time.monotonic()

    def _train_on_msck(msck_path: Path, ch_emb_ref: torch.Tensor) -> None:
        nonlocal global_step, total_ticks, total_eps, best_loss
        accum = 0
        loss_sum = 0.0
        ce_sum = 0.0
        acc_sum = 0.0
        act_sum = 0.0
        sil_sum = 0.0
        step_ticks = 0
        t_step = time.monotonic()
        opt.zero_grad(set_to_none=True)

        for ep in iter_msck_episodes(msck_path):
            rows_gpu = ep.rows.to(device)
            st_gpu = ep.state_bf16.to(device, non_blocking=True)
            hidden = forward_from_state_cut(
                store,
                adapters,
                rows_gpu,
                st_gpu,
                ep.cut_kind,
                ch_emb_ref=ch_emb_ref,
                use_checkpoint=True,
                ckpt_dtype=ckpt_dtype,
                thermal=thermal,
            )
            h_sup = hidden[rows_gpu.supervised]
            stats = chunked_readout_loss_and_backward(
                h_sup,
                rows_gpu.channels[rows_gpu.supervised],
                rows_gpu.supervised_slots,
                rows_gpu.targets,
                readout,
                lm_head_f16,
                batch_size=args.batch_size,
                silence_weight=args.silence_weight,
                backward=True,
            )
            accum += 1
            loss_sum += stats["loss"]
            ce_sum += stats["ce"]
            acc_sum += stats["acc"]
            act_sum += stats["act_acc"]
            sil_sum += stats["sil_acc"]
            step_ticks += ep.rows.num_ticks
            total_ticks += ep.rows.num_ticks
            total_eps += 1

            if accum >= args.grad_accum:
                if args.grad_accum > 1:
                    for p in trainable_params:
                        if p.grad is not None:
                            p.grad.div_(args.grad_accum)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.synchronize(device)

                global_step += 1
                dt = time.monotonic() - t_step
                t_step = time.monotonic()
                m_loss = loss_sum / accum
                m_ce = ce_sum / accum
                m_acc = acc_sum / accum
                m_act = act_sum / accum
                m_sil = sil_sum / accum
                tps = step_ticks / max(dt, 1e-6)
                vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                print(
                    f"[step {global_step} eps={total_eps} ticks={step_ticks}] "
                    f"loss={m_loss:.4f} ce={m_ce:.4f} acc={m_acc*100:.1f}% "
                    f"act={m_act*100:.1f}% sil={m_sil*100:.1f}% | "
                    f"{dt:.2f}s ({tps:.1f} ticks/s) vram={vram_gb:.2f}GiB",
                    flush=True,
                )
                with metrics_log.open("a", encoding="utf-8") as mf:
                    mf.write(
                        json.dumps(
                            {
                                "step": global_step,
                                "eps": total_eps,
                                "ticks": step_ticks,
                                "loss": m_loss,
                                "ce": m_ce,
                                "acc": m_acc,
                                "act_acc": m_act,
                                "sil_acc": m_sil,
                                "tps": tps,
                                "vram_gib": vram_gb,
                            }
                        )
                        + "\n"
                    )
                if m_loss < best_loss:
                    best_loss = m_loss
                    export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)
                if args.save_every > 0 and global_step % args.save_every == 0:
                    export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
                accum = 0
                loss_sum = ce_sum = acc_sum = act_sum = sil_sum = 0.0
                step_ticks = 0

    try:
        if args.msck_files:
            ch_ref = adapters.channel_embedding.detach().clone()
            for p in args.msck_files:
                _train_on_msck(p, ch_ref)
        else:
            assert args.train_jsonl is not None
            layout_file = REPO_ROOT / "tools" / "multistream-data" / "layout_8ch.json"
            daemon = ResidentDumpClient(
                args.inkspren_bin,
                args.model,
                args.dump_device,
                adapter_path=args.resume,
                layout_path=layout_file if n_channels == 8 else None,
            )
            with tempfile.TemporaryDirectory(prefix="msck_shard_") as td:
                shard_jsonl = Path(td) / "shard.jsonl"
                shard_msck = Path(td) / "shard.msck"
                buf: list[str] = []
                seen = 0
                shard_idx = 0
                with args.train_jsonl.open("r", encoding="utf-8") as f:
                    for line in f:
                        if not line.strip():
                            continue
                        buf.append(line)
                        seen += 1
                        if len(buf) >= args.shard_episodes or (args.max_episodes is not None and seen >= args.max_episodes):
                            shard_idx += 1
                            shard_jsonl.write_text("".join(buf), encoding="utf-8")
                            buf.clear()
                            ch_ref = adapters.channel_embedding.detach().clone()
                            t_d = time.monotonic()
                            daemon.dump_cut(args.cut_mode, shard_jsonl, shard_msck, args.max_ticks)
                            print(
                                f"[daemon] shard {shard_idx} ({args.cut_mode}) dumped in {time.monotonic() - t_d:.2f}s "
                                f"({shard_msck.stat().st_size / 1024**2:.1f} MiB)",
                                flush=True,
                            )
                            _train_on_msck(shard_msck, ch_ref)
                            export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
                            if args.train_channel_emb or args.cut_mode == "loop2":
                                daemon.swap_adapter(latest_imsa)
                            if args.max_episodes is not None and seen >= args.max_episodes:
                                break
                    if buf:
                        shard_idx += 1
                        shard_jsonl.write_text("".join(buf), encoding="utf-8")
                        ch_ref = adapters.channel_embedding.detach().clone()
                        daemon.dump_cut(args.cut_mode, shard_jsonl, shard_msck, args.max_ticks)
                        _train_on_msck(shard_msck, ch_ref)

        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
        wall = time.monotonic() - t_start
        print(
            f"[done] steps={global_step} eps={total_eps} ticks={total_ticks} "
            f"wall={wall:.1f}s avg_tps={total_ticks / max(wall, 1e-6):.1f}",
            flush=True,
        )
    except ThermalAbortError as exc:
        print(f"[thermal] ABORT: {exc}; saving {latest_imsa}", flush=True)
        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
        raise SystemExit(2) from exc
    finally:
        if daemon is not None:
            daemon.close()
        store.close()
        reader.close()


if __name__ == "__main__":
    main()

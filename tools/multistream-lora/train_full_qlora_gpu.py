#!/usr/bin/env python3
"""Full-model checkpointed QLoRA multistream trainer on ROCm/CUDA GPU.

Runs Inkling 2 Mini's exact 48-slot multi-stream forward/backward directly on GPU
(RX 9070 XT `gfx1201` on `cuda:1` or RX 6900 XT `gfx1030` on `cuda:0`) using
fused `GroupedPackedStore` (`packed_store.py` + `packed_decode.cu`), vectorized
block-chunked multi-stream attention, per-slot activation checkpointing, and
decoupled chunked `lm_head` backward.

Differentiates end-to-end through:
  - Trainable Layer-0 `channel_embedding.weight` (`[n_channels, 2304]`, f32)
  - Configurable pass-specific backbone LoRAs (`layers.{L}.{site}.lora_{a,b}`,
    f16 STE, 3 passes on loop layers 6..17, 1 pass on prelude/coda layers)
  - Full 48-slot Inkling 2 Mini traversal (Prelude L0..5, 3x Loop L6..17 with
    `loop_{q,k,v,ffn}_ctrl` + LoopCD `alpha=0.30`, Coda L18..23)
  - Full Tier-A `ImsaReadoutModule` + resident FP16 `lm_head` (`softcap=30.0`)

Exports unified native `IMSA0001` `.imsa` archives self-verified with
`export.parse_adapter()`.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

from export import (
    CHANNELS as DEFAULT_CHANNELS,
    CORE_PROJECTIONS,
    DEFAULT_EOM_ID,
    DEFAULT_LORA_ALPHA,
    DEFAULT_LORA_RANK,
    DEFAULT_PEER_ID,
    DEFAULT_SILENCE_ID,
    DEFAULT_TOOL_ID,
    E,
    LOOP_END,
    LOOP_START,
    LORA_PASSES,
    MAGIC,
    MAX_LORA_RANK,
    N_PHYS,
    OUTPUTS,
    parse_adapter,
)
from grouped_store import GroupedPackedStore
from precision import round_half
from rows import conv4
from suffix import depth, rms, routed_ffn
from thermal_guard import ThermalAbortError, ThermalGuard
from train_imsa_gpu import (
    CTRL_IDS,
    DEFAULT_IQ3_GGUF,
    ImsaReadoutModule,
    OUT_NAMES,
    VOCAB,
    make_orthogonal_channel_embedding,
)
from weights import _TYPES, Weights

# Architecture constants matching crates/inkspren-core/src/traversal.rs & attention.py
BLOCK = 6
N_PASS = 3
NH = 24
NKV = 8
HD = 128
NREL = 16
EXT = 1024
QK_CLIP = 22.627416610717773
REL_CLIP = 8.0
LOG_FLOOR = 8192.0
LOG_ALPHA = 0.10000000149011612
LOOPCD_ALPHA = 0.30
INV_SQRT5 = 1.0 / math.sqrt(5.0)

SITE_ALIASES = {
    "gate": "gate_attn",
    "sink": "attn_sink_proj",
}

SITE_DIMS: dict[str, tuple[int, int]] = {
    "wq": (E, NH * HD),
    "gate_attn": (E, NH * HD),
    "wr": (E, NH * NREL),
    "attn_sink_proj": (E, NH),
    "wk": (E, NKV * HD),
    "wv": (E, NKV * HD),
    "wo": (NH * HD, E),
}

_LAYER_RE = re.compile(r"^blk\.(\d+)\.")


# ---------------------------------------------------------------------------
# Auto-compile / load packed_decode.hsaco
# ---------------------------------------------------------------------------


def _find_hipcc() -> str:
    env_hipcc = os.environ.get("HIPCC")
    if env_hipcc and Path(env_hipcc).is_file():
        return env_hipcc
    found = shutil.which("hipcc")
    if found:
        return found
    for pattern in (
        "/nix/store/*-hipcc-*/bin/hipcc",
        "/nix/store/*-clr-*/bin/hipcc",
        "/opt/rocm/bin/hipcc",
    ):
        matches = sorted(glob.glob(pattern))
        if matches:
            return matches[-1]
    raise RuntimeError("hipcc not found in PATH, $HIPCC, /nix/store, or /opt/rocm")


def ensure_packed_module(device: torch.device, requested: Path | None) -> Path:
    if requested is not None and requested.exists() and requested.stat().st_size > 0:
        return requested

    props = torch.cuda.get_device_properties(device)
    arch = getattr(props, "gcnArchName", "").split(":")[0]
    if not arch:
        raise RuntimeError(f"could not determine GPU architecture for {device}")

    out_path = requested if requested is not None else Path(f"/tmp/packed_decode_wmma_{arch}.hsaco")
    if out_path.exists() and out_path.stat().st_size > 0:
        return out_path

    hipcc = _find_hipcc()
    src = SCRIPT_DIR / "packed_decode.cu"
    inc_kernels = REPO_ROOT / "crates" / "inkspren-gpu" / "src" / "kernels"
    tmp_out = out_path.with_suffix(f".{os.getpid()}.tmp")
    cmd = [
        hipcc,
        "--genco",
        "--no-offload-compress",
        "-DINK_FAST_WMMA",
        f"--offload-arch={arch}",
        "-O3",
        "-x",
        "hip",
        f"-I{inc_kernels}",
        f"-I{SCRIPT_DIR}",
        str(src),
        "-o",
        str(tmp_out),
    ]
    print(f"[hipcc] compiling packed_decode.cu for {arch} -> {out_path}", flush=True)
    t0 = time.monotonic()
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        tmp_out.unlink(missing_ok=True)
        raise RuntimeError(
            f"hipcc failed (code {res.returncode}):\n{res.stdout}\n{res.stderr}"
        )
    os.replace(tmp_out, out_path)
    print(f"[hipcc] compiled {out_path} ({out_path.stat().st_size / 1024:.1f} KiB) in {time.monotonic() - t0:.2f}s", flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Full-model GGUF reader & GPU-backed PackedStore
# ---------------------------------------------------------------------------


class FullWeights(Weights):
    """Unrestricted GGUF view covering all 24 physical layers, token_embd, and output."""

    _DIRECT = frozenset(
        {
            "token_embd.weight",
            "token_embd_norm.weight",
            "output_norm.weight",
            "output_res_query.weight",
            "output.weight",
        }
    )

    @classmethod
    def _allowed(cls, name: str) -> bool:
        if name in cls._DIRECT:
            return True
        m = _LAYER_RE.match(name)
        return m is not None and 0 <= int(m.group(1)) < N_PHYS

    def packed_table_rows(self, name: str, ids: Sequence[int] | np.ndarray):
        """Fetch packed rows for any rank-2 quantized table (e.g. token_embd.weight or output.weight)."""
        tensor = self._lookup(name)
        if len(tensor.dims) != 2:
            raise ValueError(f"{name}: expected rank-2 table, got dims {tensor.dims}")
        width, count = tensor.dims
        label, block_bytes, block_values = _TYPES[tensor.typ]
        if width % block_values:
            raise ValueError(f"{name}: row width {width} is not {label} block-aligned")
        ids_arr = np.asarray(ids, dtype=np.int64)
        if ids_arr.ndim != 1:
            raise TypeError("row ids must be 1-D")
        if len(ids_arr) and (int(ids_arr.min()) < 0 or int(ids_arr.max()) >= count):
            raise IndexError(f"{name}: row id outside 0..{count - 1}")
        row_bytes = (width // block_values) * block_bytes
        if len(ids_arr) == 0:
            raw = self._bytes(tensor, 0, 0)
        elif np.array_equal(ids_arr, np.arange(ids_arr[0], ids_arr[0] + len(ids_arr), dtype=np.int64)):
            raw = self._bytes(tensor, int(ids_arr[0]) * row_bytes, len(ids_arr) * row_bytes)
        else:
            packed = np.empty((len(ids_arr), row_bytes), dtype=np.uint8)
            for dst, row in enumerate(ids_arr.tolist()):
                packed[dst] = np.frombuffer(
                    self._bytes(tensor, int(row) * row_bytes, row_bytes), dtype=np.uint8
                )
            raw = memoryview(packed).cast("B")
        return tensor.typ, raw, (len(ids_arr), width)


class FullGroupedPackedStore(GroupedPackedStore):
    """GroupedPackedStore with GPU-decoded token embedding & FP16 lm_head helpers."""

    def decode_table_rows(self, name: str, ids: np.ndarray, *, chunk: int = 4096) -> torch.Tensor:
        """Decode arbitrary rows of a packed table directly on GPU into FP32."""
        self.ops.check_stream()
        n = len(ids)
        if n == 0:
            return torch.empty((0, E), dtype=torch.float32, device=self.device)
        parts: list[torch.Tensor] = []
        for start in range(0, n, chunk):
            sub_ids = ids[start : start + chunk]
            typ, raw, shape = self.reader.packed_table_rows(name, sub_ids)
            elements = shape[0] * shape[1]
            size = len(raw)
            if self.encoded is None or self.encoded.numel() < size:
                self.encoded = None
                cap = self._capacity(size, 64 * 1024 * 1024)
                self.encoded = torch.empty(cap, dtype=torch.uint8, device=self.device)
            enc = self.encoded[:size]
            self._upload(raw, enc)
            out = torch.empty(shape, dtype=torch.float32, device=self.device)
            self.ops.decode(typ, enc, out)
            self.decodes += 1
            self.decoded_bytes += elements * 4
            parts.append(out)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def embed_tokens(self, token_ids: torch.Tensor) -> torch.Tensor:
        """GPU-decode unique token embeddings and gather to match `token_ids`."""
        uniq, inv = torch.unique(token_ids, return_inverse=True)
        uniq_np = uniq.detach().cpu().numpy()
        table = self.decode_table_rows("token_embd.weight", uniq_np)
        return table[inv]

    def load_lm_head_fp16(self, vocab: int = VOCAB, chunk: int = 4096) -> torch.Tensor:
        """Decode Inkling's Q5_K output.weight on GPU once into resident FP16 VRAM (~0.86 GiB)."""
        t0 = time.monotonic()
        out = torch.empty((vocab, E), dtype=torch.float16, device=self.device)
        for start in range(0, vocab, chunk):
            end = min(vocab, start + chunk)
            ids = np.arange(start, end, dtype=np.int64)
            rows_f32 = self.decode_table_rows("output.weight", ids, chunk=chunk)
            out[start:end].copy_(rows_f32.half())
        torch.cuda.synchronize(self.device)
        gb = out.numel() * out.element_size() / (1024**3)
        print(
            f"[model] GPU-decoded resident FP16 lm_head ({vocab}x{E}, {gb:.2f} GiB) on {self.device} "
            f"in {time.monotonic() - t0:.2f}s",
            flush=True,
        )
        return out


# ---------------------------------------------------------------------------
# Multi-channel (7ch / 8ch) teacher-forced Rows with configurable sparse_ids
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeRows:
    ticks: torch.Tensor
    keys: torch.Tensor
    prev: torch.Tensor
    past: torch.Tensor
    channels: torch.Tensor
    tokens: torch.Tensor
    supervised: torch.Tensor
    supervised_slots: torch.Tensor
    targets: torch.Tensor
    num_ticks: int

    def to(self, device: torch.device) -> "EpisodeRows":
        return EpisodeRows(
            ticks=self.ticks.to(device, non_blocking=True),
            keys=self.keys.to(device, non_blocking=True),
            prev=self.prev.to(device, non_blocking=True),
            past=self.past.to(device, non_blocking=True),
            channels=self.channels.to(device, non_blocking=True),
            tokens=self.tokens.to(device, non_blocking=True),
            supervised=self.supervised.to(device, non_blocking=True),
            supervised_slots=self.supervised_slots.to(device, non_blocking=True),
            targets=self.targets.to(device, non_blocking=True),
            num_ticks=self.num_ticks,
        )


def build_episode_rows(
    ticks: list[dict],
    *,
    n_channels: int,
    max_ticks: int,
    sparse_ids: frozenset[int],
    silence_id: int = DEFAULT_SILENCE_ID,
) -> EpisodeRows | None:
    """Build chronological active rows matching `crates/inkspren-core/src/multistream/tick.rs`."""
    if not ticks:
        return None
    sliced = ticks[:max_ticks]
    if n_channels == 8:
        input_channels = (0, 1, 2, 7)
    elif n_channels == 7:
        input_channels = (0, 1, 2)
    else:
        raise ValueError(f"unsupported channel count {n_channels} (expected 7 or 8)")
    output_channels = (3, 4, 5, 6)

    feedback = [silence_id] * OUTPUTS
    conv: list[list[int]] = [[] for _ in range(n_channels)]
    tape: list[int] = []
    tokens: list[int] = []
    keys: list[int] = []
    past: list[int] = []
    channels: list[int] = []
    prev: list[list[int]] = []
    supervised: list[int] = []
    supervised_slots: list[int] = []
    targets: list[int] = []

    for tick_idx, row in enumerate(sliced):
        inputs = row["inputs"]
        teacher = row["teacher"]
        mask = row["supervised"]
        n_past = len(keys)

        # Non-silent inputs first (matching tick.rs::plan)
        for ch, tok in zip(input_channels, inputs):
            if tok is None or tok == silence_id:
                continue
            idx = len(tokens)
            channels.append(ch)
            tokens.append(int(tok))
            tape.append(tick_idx)
            past.append(n_past)
            before = conv[ch][-3:]
            prev.append([-1] * (3 - len(before)) + before)
            conv[ch].append(idx)
            if int(tok) not in sparse_ids:
                keys.append(idx)

        # Dense output feedback rows
        for slot, (ch, tok) in enumerate(zip(output_channels, feedback)):
            idx = len(tokens)
            channels.append(ch)
            tokens.append(int(tok))
            tape.append(tick_idx)
            past.append(n_past)
            before = conv[ch][-3:]
            prev.append([-1] * (3 - len(before)) + before)
            conv[ch].append(idx)
            if int(tok) not in sparse_ids:
                keys.append(idx)
            if mask[slot]:
                supervised.append(idx)
                supervised_slots.append(slot)
                targets.append(int(teacher[slot]))

        feedback = [int(t) for t in teacher]

    if not supervised:
        return None

    pad_idx = len(tokens)
    prev_padded = [[pad_idx if i == -1 else i for i in lag] for lag in prev]
    return EpisodeRows(
        ticks=torch.tensor(tape, dtype=torch.long),
        keys=torch.tensor(keys, dtype=torch.long),
        prev=torch.tensor(prev_padded, dtype=torch.long),
        past=torch.tensor(past, dtype=torch.long),
        channels=torch.tensor(channels, dtype=torch.long),
        tokens=torch.tensor(tokens, dtype=torch.long),
        supervised=torch.tensor(supervised, dtype=torch.long),
        supervised_slots=torch.tensor(supervised_slots, dtype=torch.long),
        targets=torch.tensor(targets, dtype=torch.long),
        num_ticks=len(sliced),
    )


# ---------------------------------------------------------------------------
# Vectorized block-chunked multi-stream attention & loop controllers
# ---------------------------------------------------------------------------


def _tau(past: torch.Tensor, swa: bool) -> torch.Tensor:
    if swa:
        return torch.ones_like(past, dtype=torch.float32)
    count = past.to(torch.float32) + 1.0
    return 1.0 + LOG_ALPHA * torch.log(torch.clamp(count / LOG_FLOOR, min=1.0))


def _dynamic_conv(x: torch.Tensor, coefficients: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    padded = torch.cat((x, torch.zeros_like(x[:1])))
    oldest, old, recent = padded[prev].unbind(dim=1)
    current, c_recent, c_old, c_oldest = coefficients.unbind(dim=-1)
    return (
        current[..., None] * x
        + c_recent[..., None] * recent
        + c_old[..., None] * old
        + c_oldest[..., None] * oldest
    )


def _short_conv(
    x: torch.Tensor, static: torch.Tensor, dynamic: torch.Tensor | None, prev: torch.Tensor
) -> torch.Tensor:
    flat = x.flatten(1)
    result = conv4(flat, static, prev).view_as(x)
    if dynamic is None:
        return (x + result) * INV_SQRT5
    return (x + result + _dynamic_conv(x, dynamic, prev)) * (1.0 / 3.0)


def _clip_l2(x: torch.Tensor, limit: float) -> torch.Tensor:
    factor = torch.clamp(limit / (x.square().sum(dim=-1, keepdim=True).sqrt() + 1e-6), max=1.0)
    return x * factor


def _normalise_kv(k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k = _clip_l2(k, QK_CLIP)
    v = v * torch.rsqrt(v.square().mean(dim=-1, keepdim=True) + 1e-6)
    return k, v


def _post_conv(raw: torch.Tensor, residual: torch.Tensor | int, weights: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
    return residual + (raw + conv4(raw, weights, prev)) * INV_SQRT5


def _loop_ctrl(
    u: torch.Tensor,
    m: torch.Tensor,
    store: FullGroupedPackedStore,
    layer: int,
    kind: str,
) -> torch.Tensor:
    prefix = f"blk.{layer}.loop_{kind}_ctrl"
    gh = store.linear(torch.cat((rms(u), rms(m)), dim=-1), f"{prefix}_down.weight")
    gh = round_half(gh)
    gain = store.linear(gh, f"{prefix}_gain.weight").tanh()
    forget = store.linear(gh, f"{prefix}_forget.weight").tanh()
    return u - forget * u + gain * m


def _vectorized_attention(
    q: torch.Tensor,
    rel: torch.Tensor,
    sink: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_bias: torch.Tensor,
    rows: EpisodeRows,
    swa: bool,
    block_size: int = 256,
) -> torch.Tensor:
    """Block-chunked vectorized multi-stream attention matching `attention.py` 100% exactly."""
    n_rows = q.shape[0]
    device = q.device

    cache_k = round_half(k[rows.keys])  # [K, NKV, HD]
    cache_v = round_half(v[rows.keys])  # [K, NKV, HD]
    key_ticks = rows.ticks[rows.keys]  # [K]
    n_keys = cache_k.shape[0]

    out_blocks: list[torch.Tensor] = []
    q_start = 0
    while q_start < n_rows:
        # Adapt block size when global KV is very long to keep score tensor < ~64 MiB.
        probe_end = min(q_start + block_size, n_rows)
        stop_max = int(rows.past[probe_end - 1].item()) if n_keys > 0 else 0
        if swa and stop_max > 0:
            min_tick = int(rows.ticks[q_start].item())
            k_start = int(torch.searchsorted(key_ticks[:stop_max], min_tick - (EXT - 1), right=False).item())
        else:
            k_start = 0
        k_blk = stop_max - k_start
        eff_bs = block_size if k_blk <= 2048 else max(32, min(block_size, (256 * 2048) // max(k_blk, 1)))
        q_end = min(q_start + eff_bs, n_rows)
        if q_end != probe_end:
            stop_max = int(rows.past[q_end - 1].item()) if n_keys > 0 else 0
            if swa and stop_max > 0:
                min_tick = int(rows.ticks[q_start].item())
                k_start = int(torch.searchsorted(key_ticks[:stop_max], min_tick - (EXT - 1), right=False).item())
            else:
                k_start = 0
            k_blk = stop_max - k_start

        m = q_end - q_start
        qb = q[q_start:q_end].view(m, NKV, 3, HD)
        relb = rel[q_start:q_end].view(m, NKV, 3, NREL)
        sinkb = sink[q_start:q_end].view(m, NKV, 3)
        self_k = k[q_start:q_end]  # [m, NKV, HD]
        self_v = v[q_start:q_end]  # [m, NKV, HD]

        self_score = (qb * self_k[:, :, None, :]).sum(dim=-1) + torch.einsum(
            "mghi,i->mgh", relb, rel_bias[0]
        )  # [m, NKV, 3]

        if k_blk > 0:
            pk = cache_k[k_start:stop_max]  # [k_blk, NKV, HD]
            pv = cache_v[k_start:stop_max]  # [k_blk, NKV, HD]
            scores = torch.einsum("mghd,kgd->mghk", qb, pk)

            k_idx = torch.arange(k_start, stop_max, device=device)
            valid = k_idx.unsqueeze(0) < rows.past[q_start:q_end].unsqueeze(1)  # [m, k_blk]
            dist = rows.ticks[q_start:q_end].unsqueeze(1) - key_ticks[k_start:stop_max].unsqueeze(0)
            if swa:
                valid = valid & (dist < EXT)
            near = valid & (dist < EXT)
            bias = rel_bias[dist.clamp(0, EXT - 1)]  # [m, k_blk, NREL]
            rel_scores = torch.einsum("mghi,mki->mghk", relb, bias)
            scores = scores + rel_scores * near[:, None, None, :].to(scores.dtype)
            scores = scores.masked_fill(~valid[:, None, None, :], float("-inf"))

            all_scores = torch.cat((scores, self_score.unsqueeze(-1)), dim=-1) - sinkb.unsqueeze(-1)
        else:
            all_scores = (self_score - sinkb).unsqueeze(-1)

        virtual_sink = all_scores.new_zeros((*all_scores.shape[:-1], 1))
        prob = torch.cat((all_scores, virtual_sink), dim=-1).softmax(dim=-1)[..., :-1]

        out = prob[..., -1, None] * self_v[:, :, None, :]
        if k_blk > 0:
            out = out + torch.einsum("mghk,kgd->mghd", prob[..., :-1], pv)
        out_blocks.append(out.reshape(m, NH * HD))
        q_start = q_end

    return out_blocks[0] if len(out_blocks) == 1 else torch.cat(out_blocks, dim=0)


# ---------------------------------------------------------------------------
# Trainable Pass-Specific LoRA Bank + Channel Embedding
# ---------------------------------------------------------------------------


class MultiPassLora(nn.Module):
    """Pass-specific LoRA (`[num_passes, rank, in]` / `[num_passes, out, rank]`) with F16 STE."""

    def __init__(self, in_dim: int, out_dim: int, rank: int, alpha: float, num_passes: int) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = float(alpha)
        self.num_passes = num_passes
        bound = 1.0 / math.sqrt(in_dim)
        self.a = nn.Parameter(torch.empty(num_passes, rank, in_dim, dtype=torch.float32).uniform_(-bound, bound))
        self.b = nn.Parameter(torch.zeros(num_passes, out_dim, rank, dtype=torch.float32))

    def forward(self, x: torch.Tensor, pass_idx: int) -> torch.Tensor:
        p = 0 if self.num_passes == 1 else pass_idx
        return F.linear(
            F.linear(round_half(x), round_half(self.a[p])) * (self.alpha / self.rank),
            round_half(self.b[p]),
        )


class FullBackboneAdapters(nn.Module):
    """Holds Layer-0 `channel_embedding.weight` and all configured backbone LoRAs."""

    def __init__(
        self,
        *,
        n_channels: int,
        train_channel_emb: bool,
        init_channel_emb_scale: float,
        seed: int,
        lora_layers: list[int],
        lora_sites: list[str],
        lora_rank: int,
        lora_alpha: float,
    ) -> None:
        super().__init__()
        self.n_channels = n_channels
        self.train_channel_emb = train_channel_emb
        self.lora_layers = sorted(set(lora_layers))
        self.lora_sites = list(lora_sites)
        self.lora_rank = lora_rank
        self.lora_alpha = float(lora_alpha)

        if init_channel_emb_scale > 0:
            init_ch = torch.from_numpy(
                make_orthogonal_channel_embedding(init_channel_emb_scale, seed, n_channels=n_channels)
            )
        else:
            init_ch = torch.zeros(n_channels, E, dtype=torch.float32)
        self.channel_embedding = nn.Parameter(init_ch, requires_grad=train_channel_emb)

        self.loras = nn.ModuleDict()
        for layer in self.lora_layers:
            num_passes = LORA_PASSES if LOOP_START <= layer < LOOP_END else 1
            for site in self.lora_sites:
                in_dim, out_dim = SITE_DIMS[site]
                key = self._key(layer, site)
                self.loras[key] = MultiPassLora(in_dim, out_dim, lora_rank, lora_alpha, num_passes)

    @staticmethod
    def _key(layer: int, site: str) -> str:
        return f"L{layer}_{site}"

    def get_lora(self, layer: int, site: str) -> MultiPassLora | None:
        key = self._key(layer, site)
        return self.loras[key] if key in self.loras else None

    def has_lora_on_layer(self, layer: int) -> bool:
        return layer in self.lora_layers and len(self.lora_sites) > 0

    def load_from_imsa(self, path: Path) -> None:
        parsed = parse_adapter(path.read_bytes())
        tensors = parsed["tensors"]
        payload = parsed["payload"]
        loaded_loras = 0
        with torch.no_grad():
            t_ch = tensors.get("channel_embedding.weight")
            if t_ch is not None and list(t_ch["shape"]) == [self.n_channels, E]:
                arr = np.frombuffer(
                    payload, dtype="<f4", count=self.n_channels * E, offset=t_ch["offset"]
                ).copy().reshape(self.n_channels, E)
                self.channel_embedding.copy_(torch.from_numpy(arr))
                print(f"[resume] loaded channel_embedding.weight {list(arr.shape)} from {path}", flush=True)

            for layer in self.lora_layers:
                for site in self.lora_sites:
                    prefix = f"layers.{layer}.{site}"
                    ta = tensors.get(f"{prefix}.lora_a")
                    tb = tensors.get(f"{prefix}.lora_b")
                    if ta is None or tb is None:
                        continue
                    mod = self.loras[self._key(layer, site)]
                    a_arr = np.frombuffer(
                        payload, dtype="<f2", count=int(np.prod(ta["shape"])), offset=ta["offset"]
                    ).copy().reshape(ta["shape"]).astype(np.float32)
                    b_arr = np.frombuffer(
                        payload, dtype="<f2", count=int(np.prod(tb["shape"])), offset=tb["offset"]
                    ).copy().reshape(tb["shape"]).astype(np.float32)
                    if a_arr.shape[1:] == (mod.rank, mod.in_dim) and b_arr.shape[1:] == (mod.out_dim, mod.rank):
                        if a_arr.shape[0] == mod.num_passes:
                            mod.a.copy_(torch.from_numpy(a_arr))
                            mod.b.copy_(torch.from_numpy(b_arr))
                            loaded_loras += 1
                        elif a_arr.shape[0] == 3 and mod.num_passes == 1:
                            mod.a[0].copy_(torch.from_numpy(a_arr[0]))
                            mod.b[0].copy_(torch.from_numpy(b_arr[0]))
                            loaded_loras += 1
        if loaded_loras:
            print(f"[resume] loaded {loaded_loras} LoRA pairs from {path}", flush=True)


# ---------------------------------------------------------------------------
# Full 48-slot Inkling 2 Mini Forward with Per-Slot Checkpointing
# ---------------------------------------------------------------------------


def _run_layer_slot(
    store: FullGroupedPackedStore,
    adapters: FullBackboneAdapters,
    rows: EpisodeRows,
    layer: int,
    pass_idx: int,
    cur: torch.Tensor,
    bank: tuple[torch.Tensor, ...],
    msg0: torch.Tensor | None,
    msg1: torch.Tensor | None,
) -> torch.Tensor:
    """Execute one physical layer visit (attention + post_conv + routed MoE FFN + post_conv)."""
    p = f"blk.{layer}."
    swa = (layer % BLOCK) != (BLOCK - 1)  # layers 5, 11, 17, 23 are global; others SWA

    # 1. Attention depth mix (+ loop controller on pass 1/2) -> RMS norms
    if layer == 0:
        q_in = k_in = v_in = rms(cur, store(p + "attn_norm.weight"))
        mffn = None
    else:
        mixed = depth((*bank, cur), store(p + "attn_res_query.weight"))
        if msg0 is not None and msg1 is not None:
            mq, mk, mv, mffn = depth((msg0, msg1), store(p + "loop_msg_query.weight"))
            if swa:
                uq = uk = uv = mixed[0]
            else:
                uq, uk, uv = mixed
            cq = _loop_ctrl(uq, mq, store, layer, "q")
            ck = _loop_ctrl(uk, mk, store, layer, "k")
            cv = _loop_ctrl(uv, mv, store, layer, "v")
            if swa:
                an = store(p + "attn_norm.weight")
                q_in, k_in, v_in = rms(cq, an), rms(ck, an), rms(cv, an)
            else:
                q_in = rms(cq, store(p + "attn_q_inp_norm.weight"))
                k_in = rms(ck, store(p + "attn_k_inp_norm.weight"))
                v_in = rms(cv, store(p + "attn_v_inp_norm.weight"))
        else:
            mffn = None
            if swa:
                q_in = k_in = v_in = rms(mixed[0], store(p + "attn_norm.weight"))
            else:
                q_in = rms(mixed[0], store(p + "attn_q_inp_norm.weight"))
                k_in = rms(mixed[1], store(p + "attn_k_inp_norm.weight"))
                v_in = rms(mixed[2], store(p + "attn_v_inp_norm.weight"))

    # 2. Attention projections (+ pass-specific LoRAs matching multistream.rs flags)
    ap = p + "attn_"

    def _proj(x: torch.Tensor, weight_suffix: str, site: str, out_half: bool) -> torch.Tensor:
        y = store.linear(x, ap + weight_suffix)
        lora = adapters.get_lora(layer, site)
        if out_half:
            y = round_half(y)
            if lora is not None:
                y = round_half(y + lora(x, pass_idx))
            return y
        if lora is not None:
            y = y + lora(x, pass_idx)
        return y

    q = _proj(q_in, "q.weight", "wq", out_half=True).view(-1, NH, HD)
    gate = _proj(q_in, "gate.weight", "gate_attn", out_half=True).view(-1, NH, HD)
    rel = _proj(q_in, "rel.weight", "wr", out_half=False).view(-1, NH, NREL)
    sink = _proj(q_in, "sink_proj.weight", "attn_sink_proj", out_half=False).view(-1, NH)
    k = _proj(k_in, "k.weight", "wk", out_half=False).view(-1, NKV, HD)
    v = _proj(v_in, "v.weight", "wv", out_half=False).view(-1, NKV, HD)

    if swa:
        k_dyn = v_dyn = None
    else:
        k_dyn = store.linear(k_in, ap + "k_conv_proj.weight").view(-1, NKV, 4)
        v_dyn = store.linear(v_in, ap + "v_conv_proj.weight").view(-1, NKV, 4)

    k = _short_conv(k, store(ap + "k_conv.weight"), k_dyn, rows.prev)
    v = _short_conv(v, store(ap + "v_conv.weight"), v_dyn, rows.prev)
    k, v = _normalise_kv(k, v)

    tau = _tau(rows.past, swa)
    q = _clip_l2(q * store(ap + "q_clip.weight"), QK_CLIP) * (tau[:, None, None] / math.sqrt(HD))
    rel = _clip_l2(rel * store(ap + "rel_clip.weight"), REL_CLIP) * tau[:, None, None]
    rel_bias = store(ap + "rel_bias.weight")

    attended = _vectorized_attention(q, rel, sink, k, v, rel_bias, rows, swa)
    gated = attended * gate.flatten(1).sigmoid()
    raw_wo = store.linear(gated, ap + "output.weight")
    wo_lora = adapters.get_lora(layer, "wo")
    if wo_lora is not None:
        raw_wo = raw_wo + wo_lora(gated, pass_idx)

    # 3. Attention post-conv & block-start residual bank boundary
    block_start = (layer % BLOCK) == 0
    attn_res = 0 if block_start else cur
    mid = _post_conv(raw_wo, attn_res, store(p + "attn_post_conv.weight"), rows.prev)
    bank_after = (*bank, cur) if block_start else bank

    # 4. FFN depth mix (+ loop_ffn_ctrl on pass 1/2) -> RMSNorm -> routed MoE -> post-conv
    (u_ffn,) = depth((*bank_after, mid), store(p + "ffn_res_query.weight"))
    if mffn is not None:
        u_ffn = _loop_ctrl(u_ffn, mffn, store, layer, "ffn")
    x_ffn = rms(u_ffn, store(p + "ffn_norm.weight"))
    if x_ffn.requires_grad and x_ffn.shape[0] > 1024:
        raw_ffn = torch.cat(
            [
                torch.utils.checkpoint.checkpoint(
                    lambda xc: routed_ffn(store, layer, xc),
                    x_ffn[i : i + 1024],
                    use_reentrant=False,
                )
                for i in range(0, x_ffn.shape[0], 1024)
            ],
            dim=0,
        )
    else:
        raw_ffn = routed_ffn(store, layer, x_ffn)
    return _post_conv(raw_ffn, mid, store(p + "ffn_post_conv.weight"), rows.prev)


def forward_full_model(
    store: FullGroupedPackedStore,
    adapters: FullBackboneAdapters,
    rows: EpisodeRows,
    *,
    use_checkpoint: bool = True,
    ckpt_dtype: torch.dtype | None = torch.bfloat16,
    thermal: ThermalGuard | None = None,
    thermal_check_slots: int = 2,
) -> torch.Tensor:
    """Exact 48-slot Inkling 2 Mini forward pass returning final RMS-normed hidden states `[N, 2304]`.

    When `ckpt_dtype` is set (default `torch.bfloat16`), inter-slot boundary tensors (`cur`, `bank`,
    `message`) are stored in `ckpt_dtype` while every layer slot executes internally in FP32. This
    halves checkpoint boundary VRAM across all 48 slots with negligible precision loss.
    """
    # Layer-0 embedding matching k_ms_embed: rms(token_embd, token_embd_norm) + channel_embedding
    with torch.no_grad():
        raw_emb = store.embed_tokens(rows.tokens)
        normed_emb = rms(raw_emb, store("token_embd_norm.weight"))
    cur = normed_emb + adapters.channel_embedding[rows.channels]
    if ckpt_dtype is not None:
        cur = cur.to(ckpt_dtype)

    grad_active = cur.requires_grad
    bank: list[torch.Tensor] = []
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

    def _dispatch(layer: int, pass_idx: int, cur_in: torch.Tensor, bank_in: list[torch.Tensor], msg: tuple[torch.Tensor, torch.Tensor] | None) -> torch.Tensor:
        nonlocal grad_active
        _maybe_cool()
        if adapters.has_lora_on_layer(layer):
            grad_active = True
        if not grad_active:
            with torch.no_grad():
                m0, m1 = msg if msg is not None else (None, None)
                return _run_slot_cast(layer, pass_idx, cur_in, tuple(bank_in), m0, m1)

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

    # Prelude: L0..5 (pass 0)
    for layer in range(0, LOOP_START):
        next_cur = _dispatch(layer, 0, cur, bank, None)
        if layer % BLOCK == 0:
            bank.append(cur)
        cur = next_cur

    prelude_cur = cur
    prelude_bank = list(bank)
    message: tuple[torch.Tensor, torch.Tensor] | None = None
    loopcd_ref: tuple[torch.Tensor, torch.Tensor] | None = None

    # Loop: 3 passes over L6..17
    for pass_idx in range(N_PASS):
        if pass_idx > 0:
            cur = prelude_cur
            bank = list(prelude_bank)
        for layer in range(LOOP_START, LOOP_END):
            next_cur = _dispatch(layer, pass_idx, cur, bank, message)
            if layer % BLOCK == 0:
                bank.append(cur)
            cur = next_cur
        # bank is [emb, prelude, mid_L12]; cur is end_L17
        mid_vec = bank[len(prelude_bank) + 1]
        if pass_idx == 0:
            loopcd_ref = (mid_vec, cur)
        message = (mid_vec, cur)

    # LoopCD hidden extrapolation before L18
    assert loopcd_ref is not None
    if ckpt_dtype is not None:
        bank[-1] = (bank[-1].float() + LOOPCD_ALPHA * (bank[-1].float() - loopcd_ref[0].float())).to(ckpt_dtype)
        cur = (cur.float() + LOOPCD_ALPHA * (cur.float() - loopcd_ref[1].float())).to(ckpt_dtype)
    else:
        bank[-1] = bank[-1] + LOOPCD_ALPHA * (bank[-1] - loopcd_ref[0])
        cur = cur + LOOPCD_ALPHA * (cur - loopcd_ref[1])

    # Coda: L18..23 (pass 0)
    for layer in range(LOOP_END, N_PHYS):
        next_cur = _dispatch(layer, 0, cur, bank, None)
        if layer % BLOCK == 0:
            bank.append(cur)
        cur = next_cur

    # Final depth mix + output_norm (always FP32)
    final_inputs = tuple(t.float() for t in (*bank, cur)) if ckpt_dtype is not None else (*bank, cur)
    (final_u,) = depth(final_inputs, store("output_res_query.weight"))
    return rms(final_u, store("output_norm.weight"))


# ---------------------------------------------------------------------------
# Decoupled Chunked lm_head Forward/Backward
# ---------------------------------------------------------------------------


def chunked_readout_loss_and_backward(
    h_sup: torch.Tensor,
    ch_sup: torch.Tensor,
    sl_sup: torch.Tensor,
    tgt_sup: torch.Tensor,
    readout: ImsaReadoutModule,
    lm_head_f16: torch.Tensor,
    *,
    batch_size: int,
    silence_weight: float,
    backward: bool,
) -> dict[str, float]:
    """Compute exact weighted CE loss across all supervised rows in chunks without blowing VRAM.

    When `backward=True`, accumulates exact gradients into `readout.parameters()` AND
    backpropagates `dL/dh_sup` through `h_sup` into the 48-slot backbone.
    """
    n_sup = h_sup.shape[0]
    w_all = torch.where(
        tgt_sup == DEFAULT_SILENCE_ID,
        torch.full((n_sup,), silence_weight, dtype=torch.float32, device=h_sup.device),
        torch.ones((n_sup,), dtype=torch.float32, device=h_sup.device),
    )
    denom = w_all.sum().clamp_min(1e-6)

    h_leaf = h_sup.detach().requires_grad_(True) if backward else h_sup

    total_weighted_loss = 0.0
    total_ce = 0.0
    correct = 0
    sil_n = 0
    sil_ok = 0
    act_n = 0
    act_ok = 0
    ctrl_n = 0
    ctrl_ok = 0

    for start in range(0, n_sup, batch_size):
        end = min(n_sup, start + batch_size)
        logits = readout.forward_logits(h_leaf[start:end], ch_sup[start:end], sl_sup[start:end], lm_head_f16)
        tgt_c = tgt_sup[start:end]
        per_row = F.cross_entropy(logits, tgt_c, reduction="none")
        w_c = w_all[start:end]
        chunk_loss = (per_row * w_c).sum() / denom
        if backward:
            chunk_loss.backward()

        with torch.no_grad():
            total_weighted_loss += float(chunk_loss.item())
            total_ce += float(per_row.sum().item())
            preds = logits.argmax(dim=-1)
            hit = preds == tgt_c
            correct += int(hit.sum().item())
            is_sil = tgt_c == DEFAULT_SILENCE_ID
            sil_n += int(is_sil.sum().item())
            sil_ok += int((hit & is_sil).sum().item())
            act_n += int((~is_sil).sum().item())
            act_ok += int((hit & ~is_sil).sum().item())
            is_ctrl = (tgt_c == CTRL_IDS[0]) | (tgt_c == CTRL_IDS[1]) | (tgt_c == CTRL_IDS[2])
            ctrl_n += int(is_ctrl.sum().item())
            ctrl_ok += int((hit & is_ctrl).sum().item())

    if backward:
        assert h_leaf.grad is not None
        if h_sup.requires_grad:
            h_sup.backward(h_leaf.grad)

    return {
        "loss": total_weighted_loss,
        "ce": total_ce / max(n_sup, 1),
        "n_sup": float(n_sup),
        "acc": correct / max(n_sup, 1),
        "sil_acc": sil_ok / max(sil_n, 1) if sil_n else 0.0,
        "act_acc": act_ok / max(act_n, 1) if act_n else 0.0,
        "ctrl_acc": ctrl_ok / max(ctrl_n, 1) if ctrl_n else 0.0,
    }


# ---------------------------------------------------------------------------
# Full IMSA0001 Export (channel_embedding + all LoRAs + Tier-A Readout)
# ---------------------------------------------------------------------------


def export_full_imsa(
    adapters: FullBackboneAdapters,
    readout: ImsaReadoutModule,
    out_path: Path,
    *,
    native_framing: bool = True,
    channels_layout: list[dict] | None = None,
) -> None:
    """Export unified native `IMSA0001` archive and self-verify with `export.parse_adapter`."""
    entries: list[tuple[str, str, np.ndarray]] = []
    entries.append(
        ("channel_embedding.weight", "f32", adapters.channel_embedding.detach().cpu().numpy().astype("<f4"))
    )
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

    n_lora_pairs = 0
    for layer in adapters.lora_layers:
        for site in adapters.lora_sites:
            mod = adapters.loras[adapters._key(layer, site)]
            a16 = mod.a.detach().cpu().numpy().astype("<f2")
            b16 = mod.b.detach().cpu().numpy().astype("<f2")
            if not (np.all(np.isfinite(a16)) and np.all(np.isfinite(b16))):
                raise ValueError(f"layers.{layer}.{site}: non-finite f16 LoRA weights")
            entries.append((f"layers.{layer}.{site}.lora_a", "f16", a16))
            entries.append((f"layers.{layer}.{site}.lora_b", "f16", b16))
            n_lora_pairs += 1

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

    header: dict = {
        "silence_token_id": DEFAULT_SILENCE_ID,
        "tool_token_id": DEFAULT_TOOL_ID,
        "peer_token_id": DEFAULT_PEER_ID,
        "end_message_token_id": DEFAULT_EOM_ID,
        "native_framing": native_framing,
        "preamble": "",
        "lora_rank": adapters.lora_rank,
        "lora_alpha": float(adapters.lora_alpha),
        "out_head_rank": readout.head_rank,
        "tensors": directory,
    }
    if channels_layout is not None:
        header["channels"] = channels_layout

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    blob = MAGIC + struct.pack("<I", len(hdr_bytes)) + hdr_bytes + bytes(payload)
    parse_adapter(blob)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(f".{os.getpid()}.tmp")
    tmp_path.write_bytes(blob)
    os.replace(tmp_path, out_path)
    print(
        f"[export] wrote verified IMSA0001 ({n_lora_pairs} LoRA pairs r={adapters.lora_rank}, "
        f"head_rank={readout.head_rank}, ch={adapters.n_channels}, {len(blob) / 1024**2:.2f} MiB) -> {out_path}",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Parsing helpers & JSONL episode loader
# ---------------------------------------------------------------------------


def parse_layer_spec(spec: str) -> list[int]:
    spec = spec.strip()
    if not spec or spec.lower() == "none":
        return []
    layers: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            if not (0 <= lo <= hi < N_PHYS):
                raise ValueError(f"invalid layer range {part!r} (valid 0..{N_PHYS - 1})")
            layers.update(range(lo, hi + 1))
        else:
            v = int(part)
            if not (0 <= v < N_PHYS):
                raise ValueError(f"invalid layer {v} (valid 0..{N_PHYS - 1})")
            layers.add(v)
    return sorted(layers)


def parse_sites(spec: str) -> list[str]:
    spec = spec.strip()
    if not spec or spec.lower() == "none":
        return []
    sites: list[str] = []
    for raw in spec.split(","):
        s = raw.strip()
        if not s:
            continue
        s = SITE_ALIASES.get(s, s)
        if s not in CORE_PROJECTIONS:
            raise ValueError(f"unsupported LoRA site {raw!r}; valid: {CORE_PROJECTIONS} (aliases: gate, sink)")
        if s not in sites:
            sites.append(s)
    return sites


def parse_sparse_ids(spec: str) -> frozenset[int]:
    ids: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if part:
            ids.add(int(part))
    return frozenset(ids)


def detect_layout(jsonl_path: Path) -> tuple[int, list[dict] | None]:
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            ep = json.loads(line)
            ticks = ep.get("ticks") or []
            if ticks:
                n_in = len(ticks[0]["inputs"])
                if n_in == 4:
                    layout_path = REPO_ROOT / "tools" / "multistream-data" / "layout_8ch.json"
                    layout = json.loads(layout_path.read_text(encoding="utf-8"))
                    return len(layout), layout
                return DEFAULT_CHANNELS, None
    return DEFAULT_CHANNELS, None


def iter_episodes(jsonl_path: Path, max_episodes: int | None = None):
    count = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)
            count += 1
            if max_episodes is not None and count >= max_episodes:
                break


def parse_ckpt_dtype(spec: str) -> torch.dtype | None:
    s = spec.strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp32", "float32", "none"):
        return None
    raise ValueError(f"unsupported --ckpt-dtype {spec!r} (expected bf16 or fp32)")


@torch.no_grad()
def evaluate_jsonl(
    eval_jsonl: Path,
    store: FullGroupedPackedStore,
    adapters: FullBackboneAdapters,
    readout: ImsaReadoutModule,
    lm_head_f16: torch.Tensor,
    device: torch.device,
    *,
    n_channels: int,
    max_ticks: int,
    max_episodes: int | None,
    sparse_ids: frozenset[int],
    batch_size: int,
    silence_weight: float,
    thermal: ThermalGuard | None = None,
) -> dict[str, float]:
    adapters.eval()
    readout.eval()
    sum_loss = 0.0
    sum_ce = 0.0
    sum_acc = 0.0
    sum_act = 0.0
    sum_sil = 0.0
    n_ep = 0
    for ep in iter_episodes(eval_jsonl, max_episodes=max_episodes):
        rows = build_episode_rows(
            ep.get("ticks") or [],
            n_channels=n_channels,
            max_ticks=max_ticks,
            sparse_ids=sparse_ids,
        )
        if rows is None:
            continue
        rows = rows.to(device)
        hidden = forward_full_model(store, adapters, rows, use_checkpoint=False, ckpt_dtype=None, thermal=thermal)
        h_sup = hidden[rows.supervised]
        m = chunked_readout_loss_and_backward(
            h_sup,
            rows.channels[rows.supervised],
            rows.supervised_slots,
            rows.targets,
            readout,
            lm_head_f16,
            batch_size=batch_size,
            silence_weight=silence_weight,
            backward=False,
        )
        sum_loss += m["loss"]
        sum_ce += m["ce"]
        sum_acc += m["acc"]
        sum_act += m["act_acc"]
        sum_sil += m["sil_acc"]
        n_ep += 1
    adapters.train()
    readout.train()
    denom = max(n_ep, 1)
    return {
        "eval_episodes": float(n_ep),
        "eval_loss": sum_loss / denom,
        "eval_ce": sum_ce / denom,
        "eval_acc": sum_acc / denom,
        "eval_act_acc": sum_act / denom,
        "eval_sil_acc": sum_sil / denom,
    }


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Full-model 48-slot checkpointed QLoRA multistream trainer")
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--packed-module", type=Path, default=None)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--eval-jsonl", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("runs/full_qlora"))
    ap.add_argument("--device", default="cuda:1")
    ap.add_argument("--cache-gib", type=float, default=5.0)
    ap.add_argument("--vram-fraction", type=float, default=0.78, help="Hard per-process VRAM fraction cap (keeps display compositor safe)")
    ap.add_argument("--ckpt-dtype", type=str, default="bf16", choices=("bf16", "fp32"), help="Inter-slot checkpoint boundary dtype (bf16 halves checkpoint VRAM)")
    ap.add_argument("--thermal-pause-junction", type=float, default=86.0)
    ap.add_argument("--thermal-resume-junction", type=float, default=70.0)
    ap.add_argument("--thermal-abort-junction", type=float, default=98.0)
    ap.add_argument("--thermal-check-slots", type=int, default=2, help="Check GPU thermals every N layer slots on cuda:0")
    ap.add_argument("--max-ticks", type=int, default=1024)
    ap.add_argument("--max-episodes", type=int, default=None)
    ap.add_argument("--eval-max-episodes", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--grad-accum", type=int, default=1)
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
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not 1 <= args.lora_rank <= MAX_LORA_RANK:
        raise ValueError(f"--lora-rank must be in 1..{MAX_LORA_RANK}, got {args.lora_rank}")

    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise ValueError(f"GPU device required, got {args.device!r}")
    torch.cuda.set_device(device)
    if 0.0 < args.vram_fraction < 1.0:
        torch.cuda.set_per_process_memory_fraction(args.vram_fraction, device)
    torch.cuda.reset_peak_memory_stats(device)

    dev_idx = device.index if device.index is not None else 0
    thermal = (
        ThermalGuard(
            card="card1",
            pause_junction=args.thermal_pause_junction,
            resume_junction=args.thermal_resume_junction,
            abort_junction=args.thermal_abort_junction,
            check_interval_steps=1,
        )
        if dev_idx == 0
        else None
    )
    ckpt_dtype = parse_ckpt_dtype(args.ckpt_dtype)
    props = torch.cuda.get_device_properties(device)
    print(
        f"[init] device={device} ({props.name}, {getattr(props, 'gcnArchName', 'unknown')}, "
        f"{props.total_memory / 1024**3:.1f} GiB) ckpt_dtype={args.ckpt_dtype}"
        + (f" | thermal={thermal.status_str()}" if thermal else " | thermal=skipped(cuda:1)"),
        flush=True,
    )

    module_path = ensure_packed_module(device, args.packed_module)
    n_channels, channels_layout = detect_layout(args.train_jsonl)
    lora_layers = parse_layer_spec(args.lora_layers)
    lora_sites = parse_sites(args.lora_sites)
    sparse_ids = parse_sparse_ids(args.sparse_ids)

    print(
        f"[config] channels={n_channels} sparse_ids={sorted(sparse_ids)} max_ticks={args.max_ticks} "
        f"lora_layers={lora_layers} lora_sites={lora_sites} rank={args.lora_rank} alpha={args.lora_alpha} "
        f"train_ch_emb={args.train_channel_emb} head_rank={args.head_rank}",
        flush=True,
    )

    reader = FullWeights(args.model)
    cache_bytes = int(args.cache_gib * (1024**3))
    store = FullGroupedPackedStore(
        reader,
        device,
        cache_bytes,
        module_path,
        fused=True,
        automatic=False,
    )
    lm_head_f16 = store.load_lm_head_fp16(VOCAB)

    adapters = FullBackboneAdapters(
        n_channels=n_channels,
        train_channel_emb=args.train_channel_emb,
        init_channel_emb_scale=args.init_channel_emb_scale,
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

    trainable_params = [p for p in list(adapters.parameters()) + list(readout.parameters()) if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable_params)
    print(f"[model] trainable parameters: {n_trainable:,} ({n_trainable * 4 / 1024**2:.2f} MiB fp32)", flush=True)

    opt = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    best_imsa = args.work_dir / "best.imsa"
    latest_imsa = args.work_dir / "latest.imsa"
    metrics_log = args.work_dir / "metrics.jsonl"

    best_loss = float("inf")
    global_step = 0
    total_ticks = 0
    t_train_start = time.monotonic()

    try:
        opt.zero_grad(set_to_none=True)
        accum_count = 0
        for epoch in range(1, args.epochs + 1):
            for ep_idx, ep in enumerate(iter_episodes(args.train_jsonl, max_episodes=args.max_episodes), start=1):
                rows = build_episode_rows(
                    ep.get("ticks") or [],
                    n_channels=n_channels,
                    max_ticks=args.max_ticks,
                    sparse_ids=sparse_ids,
                )
                if rows is None:
                    continue

                if thermal is not None:
                    thermal.check(sync_fn=lambda: torch.cuda.synchronize(device), force=True)

                t_step = time.monotonic()
                rows = rows.to(device)
                hidden = forward_full_model(
                    store,
                    adapters,
                    rows,
                    use_checkpoint=True,
                    ckpt_dtype=ckpt_dtype,
                    thermal=thermal,
                    thermal_check_slots=args.thermal_check_slots,
                )
                h_sup = hidden[rows.supervised]
                stats = chunked_readout_loss_and_backward(
                    h_sup,
                    rows.channels[rows.supervised],
                    rows.supervised_slots,
                    rows.targets,
                    readout,
                    lm_head_f16,
                    batch_size=args.batch_size,
                    silence_weight=args.silence_weight,
                    backward=True,
                )
                accum_count += 1

                if not math.isfinite(stats["loss"]):
                    raise RuntimeError(f"non-finite loss {stats['loss']} at epoch={epoch} ep={ep_idx}")

                if accum_count >= args.grad_accum:
                    if args.grad_accum > 1:
                        for p in trainable_params:
                            if p.grad is not None:
                                p.grad.div_(args.grad_accum)

                    # Collect key gradient norms before stepping
                    ch_gn = (
                        float(adapters.channel_embedding.grad.norm().item())
                        if adapters.channel_embedding.grad is not None
                        else 0.0
                    )
                    head_gn = (
                        float(readout.head_w2.grad.norm().item())
                        if readout.head_w2 is not None and readout.head_w2.grad is not None
                        else float(readout.output_channel_embedding.grad.norm().item())
                        if readout.output_channel_embedding.grad is not None
                        else 0.0
                    )
                    lora_gns: dict[str, float] = {}
                    for probe_layer, probe_site in (
                        (lora_layers[0], lora_sites[0]) if lora_layers and lora_sites else (-1, ""),
                        (lora_layers[-1], "wo" if "wo" in lora_sites else (lora_sites[-1] if lora_sites else "")),
                    ):
                        if probe_layer < 0 or not probe_site:
                            continue
                        mod = adapters.get_lora(probe_layer, probe_site)
                        if mod is not None:
                            lora_gns[f"L{probe_layer}.{probe_site}.a"] = (
                                float(mod.a.grad.norm().item()) if mod.a.grad is not None else 0.0
                            )
                            lora_gns[f"L{probe_layer}.{probe_site}.b"] = (
                                float(mod.b.grad.norm().item()) if mod.b.grad is not None else 0.0
                            )

                    if args.grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(trainable_params, args.grad_clip)
                    opt.step()
                    opt.zero_grad(set_to_none=True)
                    accum_count = 0
                    global_step += 1

                    torch.cuda.synchronize(device)
                    dt = time.monotonic() - t_step
                    total_ticks += rows.num_ticks
                    tps = rows.num_ticks / max(dt, 1e-6)
                    vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
                    gn_str = " ".join(f"{k}={v:.4e}" for k, v in lora_gns.items())
                    print(
                        f"[step {global_step} ep={ep_idx} ticks={rows.num_ticks} rows={len(rows.tokens)} "
                        f"keys={len(rows.keys)} sup={int(stats['n_sup'])}] "
                        f"loss={stats['loss']:.4f} ce={stats['ce']:.4f} acc={stats['acc']*100:.1f}% "
                        f"act={stats['act_acc']*100:.1f}% sil={stats['sil_acc']*100:.1f}% | "
                        f"{dt:.2f}s ({tps:.1f} ticks/s) vram={vram_gb:.2f}GiB | "
                        f"gn: ch_emb={ch_gn:.4e} head={head_gn:.4e} {gn_str}",
                        flush=True,
                    )

                    rec = {
                        "step": global_step,
                        "epoch": epoch,
                        "ep": ep_idx,
                        "ticks": rows.num_ticks,
                        "rows": int(len(rows.tokens)),
                        "keys": int(len(rows.keys)),
                        "dt_s": dt,
                        "ticks_per_s": tps,
                        "vram_gib": vram_gb,
                        "ch_emb_grad_norm": ch_gn,
                        "head_grad_norm": head_gn,
                        "lora_grad_norms": lora_gns,
                        **stats,
                    }
                    with metrics_log.open("a", encoding="utf-8") as mf:
                        mf.write(json.dumps(rec) + "\n")

                    if stats["loss"] < best_loss and args.eval_jsonl is None:
                        best_loss = stats["loss"]
                        export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)

                    if args.save_every > 0 and global_step % args.save_every == 0:
                        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)

                    if (
                        args.eval_jsonl is not None
                        and args.eval_every > 0
                        and global_step % args.eval_every == 0
                    ):
                        ev = evaluate_jsonl(
                            args.eval_jsonl,
                            store,
                            adapters,
                            readout,
                            lm_head_f16,
                            device,
                            n_channels=n_channels,
                            max_ticks=args.max_ticks,
                            max_episodes=args.eval_max_episodes,
                            sparse_ids=sparse_ids,
                            batch_size=args.batch_size,
                            silence_weight=args.silence_weight,
                        )
                        print(
                            f"[eval step {global_step}] loss={ev['eval_loss']:.4f} ce={ev['eval_ce']:.4f} "
                            f"acc={ev['eval_acc']*100:.1f}% act={ev['eval_act_acc']*100:.1f}% "
                            f"sil={ev['eval_sil_acc']*100:.1f}% ({int(ev['eval_episodes'])} eps)",
                            flush=True,
                        )
                        if ev["eval_loss"] < best_loss:
                            best_loss = ev["eval_loss"]
                            export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)

        # Always write final latest.imsa (and best.imsa if not yet written)
        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
        if not best_imsa.exists():
            export_full_imsa(adapters, readout, best_imsa, channels_layout=channels_layout)

        wall = time.monotonic() - t_train_start
        vram_gb = torch.cuda.max_memory_allocated(device) / (1024**3)
        print(
            f"[done] steps={global_step} total_ticks={total_ticks} wall={wall:.2f}s "
            f"avg_tps={total_ticks / max(wall, 1e-6):.1f} peak_vram={vram_gb:.2f}GiB",
            flush=True,
        )
    except ThermalAbortError as exc:
        print(f"[thermal] ABORT: {exc}; saving checkpoint to {latest_imsa}", flush=True)
        export_full_imsa(adapters, readout, latest_imsa, channels_layout=channels_layout)
        raise SystemExit(2) from exc
    finally:
        store.close()
        reader.close()


if __name__ == "__main__":
    main()

"""Zero-copy loader for inkspren's binary teacher-tap shards (`shard.bin`)
and bit-exact Inkling 2 Mini full-attention teacher probability computation.
"""

from __future__ import annotations

import mmap
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import torch


_KV8_BIT_WEIGHTS = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.int32)


@dataclass
class TapShard:
    num_visits: int
    seq_len: int
    num_queries: int
    hidden_size: int
    n_heads: int
    n_kv: int
    head_dim: int
    n_rel: int
    rel_ext: int
    is_kv8: bool
    full_slots: np.ndarray  # [8] uint32
    q_pos: np.ndarray       # [M] uint32
    h_k: np.ndarray         # [8, L, E] float16
    h_q: np.ndarray         # [8, M, E] float16
    q_scaled: np.ndarray    # [8, M, NH, HD] float16
    r_scaled: np.ndarray    # [8, M, NH, NREL] float16
    relbias: np.ndarray     # [8, EXT, NREL] float16
    sink: np.ndarray        # [8, M, NH] float32
    k_raw: np.ndarray       # [8, NKV, L, HD] int8 (kv8) or float16 (fp16)
    _mm: mmap.mmap
    _fp: object

    def close(self) -> None:
        self.full_slots = None
        self.q_pos = None
        self.h_k = None
        self.h_q = None
        self.q_scaled = None
        self.r_scaled = None
        self.relbias = None
        self.sink = None
        self.k_raw = None
        try:
            self._mm.close()
        finally:
            self._fp.close()

    def __enter__(self) -> "TapShard":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def visit_tensors(
        self, visit_idx: int, device: torch.device | str = "cpu"
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return (h_k [L, E], h_q [M, E], query_idx [M], target_p [M, L]) for one visit.

        `target_p` matches inkspren's exact KV8/FP16 full-attention softmax:
          - Per-head softmax includes the zero-logit sink (`t = acc - sink[H]`, denom += exp(-max)),
            so sink-dominated heads naturally receive low weight when aggregating across the 24 Q heads.
          - Exact relative-position bias is added for `0 <= q_pos - k_pos < 1024`.
          - Finally L1-normalized across causal key positions so `target_p.sum(-1) == 1`.
        """
        v = visit_idx
        L = self.seq_len
        M = self.num_queries
        NH = self.n_heads
        NKV = self.n_kv
        G = NH // NKV  # 3 Q heads per KV head
        HD = self.head_dim

        q_pos = torch.from_numpy(self.q_pos.astype(np.int64, copy=True)).to(device)
        h_k = torch.from_numpy(np.array(self.h_k[v], copy=True)).to(device=device, dtype=torch.float32)
        h_q = torch.from_numpy(np.array(self.h_q[v], copy=True)).to(device=device, dtype=torch.float32)

        q_sc = torch.from_numpy(np.array(self.q_scaled[v], copy=True)).to(device=device, dtype=torch.float32)
        r_sc = torch.from_numpy(np.array(self.r_scaled[v], copy=True)).to(device=device, dtype=torch.float32)
        relb = torch.from_numpy(np.array(self.relbias[v], copy=True)).to(device=device, dtype=torch.float32)
        sink = torch.from_numpy(np.array(self.sink[v], copy=True)).to(device=device, dtype=torch.float32)

        # Decode K: [NKV, L, HD] float32
        if self.is_kv8:
            k_i8 = torch.from_numpy(np.array(self.k_raw[v], copy=True)).to(device=device)  # [NKV, L, HD] int8
            bits = k_i8[..., :8].to(torch.int32) & 1
            code = (bits * _KV8_BIT_WEIGHTS.to(device)).sum(dim=-1, dtype=torch.int32)  # [NKV, L] int32
            scale_bits = ((((code >> 3) + 110) << 23) | ((code & 7) << 20)).to(torch.int32)
            scale = scale_bits.view(torch.float32)  # [NKV, L]
            k_f32 = k_i8.to(torch.float32) * scale.unsqueeze(-1)
        else:
            k_f32 = torch.from_numpy(np.array(self.k_raw[v], copy=True)).to(device=device, dtype=torch.float32)

        # Accumulate non-sink attention mass across the 8 KV groups (24 Q heads)
        # Process one KV group at a time to keep peak memory tiny even at L=96k!
        q_sc = q_sc.view(M, NKV, G, HD)
        r_sc = r_sc.view(M, NKV, G, self.n_rel)
        sink = sink.view(M, NKV, G)

        key_pos = torch.arange(L, device=device)  # [L]
        causal = key_pos.unsqueeze(0) <= q_pos.unsqueeze(1)  # [M, L]
        q_pos_list = q_pos.tolist()

        target_sum = torch.zeros((M, L), dtype=torch.float32, device=device)
        for g in range(NKV):
            # qg: [M * G, HD], kg: [L, HD] -> logits: [M, G, L]
            qg = q_sc[:, g, :, :].reshape(M * G, HD)
            kg = k_f32[g]  # [L, HD]
            logits = torch.matmul(qg, kg.t()).view(M, G, L)

            # Add exact relative-position bias for 0 <= q_pos[m] - p < EXT
            # rg: [M, G, NREL] @ relb.t() [NREL, EXT] -> [M, G, EXT]
            rb_mg = torch.matmul(r_sc[:, g, :, :], relb.t())  # [M, G, EXT]
            for m, qp in enumerate(q_pos_list):
                p0 = max(0, qp - self.rel_ext + 1)
                span = qp - p0 + 1
                # d runs from (qp - p0) down to 0
                logits[m, :, p0 : qp + 1] += rb_mg[m, :, :span].flip(-1)

            # Subtract sink and apply causal mask
            logits = logits - sink[:, g, :].unsqueeze(-1)
            logits.masked_fill_(~causal.unsqueeze(1), float("-inf"))

            # Softmax with zero-logit sink: denom = sum(exp(t - mx)) + exp(0 - mx)
            mx = torch.clamp(logits.amax(dim=-1, keepdim=True), min=0.0)
            exp_l = torch.exp(logits - mx)
            denom = exp_l.sum(dim=-1, keepdim=True) + torch.exp(-mx)
            probs = exp_l / denom.clamp(min=1e-12)  # [M, G, L], sums to (1 - p_sink)
            target_sum += probs.sum(dim=1)  # [M, L]

        target_p = target_sum / target_sum.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return h_k, h_q, q_pos, target_p


def load_tap_shard(path: str | Path) -> TapShard:
    fp = open(path, "rb")
    mm = mmap.mmap(fp.fileno(), 0, access=mmap.ACCESS_READ)
    magic = mm[0:4]
    if magic != b"INKT":
        mm.close()
        fp.close()
        raise ValueError(f"Invalid shard magic {magic!r} in {path}")
    vals = struct.unpack("<11I", mm[4:48])
    version, nv, L, M, E, NH, NKV, HD, NREL, EXT, is_kv8 = vals
    if version != 1:
        mm.close()
        fp.close()
        raise ValueError(f"Unsupported shard version {version}")

    off = 64

    def take(shape, dtype):
        nonlocal off
        n = 1
        for s in shape:
            n *= s
        nbytes = n * np.dtype(dtype).itemsize
        arr = np.frombuffer(mm, dtype=dtype, count=n, offset=off).reshape(shape)
        off += nbytes
        return arr

    full_slots = take((nv,), np.uint32)
    q_pos = take((M,), np.uint32)
    h_k = take((nv, L, E), np.float16)
    h_q = take((nv, M, E), np.float16)
    q_scaled = take((nv, M, NH, HD), np.float16)
    r_scaled = take((nv, M, NH, NREL), np.float16)
    relbias = take((nv, EXT, NREL), np.float16)
    sink = take((nv, M, NH), np.float32)
    k_raw = take((nv, NKV, L, HD), np.int8 if is_kv8 else np.float16)

    return TapShard(
        num_visits=nv,
        seq_len=L,
        num_queries=M,
        hidden_size=E,
        n_heads=NH,
        n_kv=NKV,
        head_dim=HD,
        n_rel=NREL,
        rel_ext=EXT,
        is_kv8=bool(is_kv8),
        full_slots=full_slots,
        q_pos=q_pos,
        h_k=h_k,
        h_q=h_q,
        q_scaled=q_scaled,
        r_scaled=r_scaled,
        relbias=relbias,
        sink=sink,
        k_raw=k_raw,
        _mm=mm,
        _fp=fp,
    )

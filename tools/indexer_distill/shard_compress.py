"""Compact lossy-h_k + lossless-tail compressor for `INKT` teacher shards.

Format (`INKQ` v1, wrapped in a zstd stream `.qshard.zst`):
  - Original 64-byte `INKT` header (verbatim)
  - `full_slots` [nv] u32 + `q_pos` [M] u32 (verbatim)
  - 16-byte `INKQ` sub-header: magic b"INKQ", version=1 (u32), group_size=128 (u32), reserved=0 (u32)
  - For each visit v in 0..nv:
      - `hk_q` [L, E] int8 (symmetric per-group-128 quantized from f16)
      - `hk_sc` [L, E // group_size] f16
  - Remainder of original `INKT` shard verbatim (lossless `h_q`, `q_scaled`, `r_scaled`, `relbias`, `sink`, `k_exact`).

Streams visit-by-visit (~250 MB peak RAM) and evicts page cache via POSIX_FADV_DONTNEED.
Typical ratio: ~2.2-2.4x smaller (~1.0% rel L2 on h_k, 100% lossless on exact KV8 keys & queries).
"""

from __future__ import annotations

import os
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np

INKQ_MAGIC = b"INKQ"
DEFAULT_GROUP_SIZE = 128


def _fadvise_dontneed(fd: int) -> None:
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    except OSError:
        pass


def compress_shard_q8(
    src_bin: Path,
    dst_qshard: Path,
    group_size: int = DEFAULT_GROUP_SIZE,
    zstd_level: int = 3,
    zstd_threads: int = 4,
) -> int:
    """Compress a raw INKT shard.bin into a .qshard.zst file. Returns output size in bytes."""
    tmp_dst = dst_qshard.with_suffix(dst_qshard.suffix + ".tmp")
    with src_bin.open("rb") as f_in:
        hdr = f_in.read(64)
        if len(hdr) != 64 or hdr[:4] != b"INKT":
            raise ValueError(f"{src_bin} is not a valid INKT shard")
        _, _ver, nv, L, M, E, _NH, _NKV, _HD, _NREL, _EXT, _is_kv8 = struct.unpack("<4s11I", hdr[:48])
        if E % group_size != 0:
            raise ValueError(f"E={E} not divisible by group_size={group_size}")
        ng = E // group_size
        meta_bytes = f_in.read(nv * 4 + M * 4)

        with tmp_dst.open("wb") as f_out:
            proc = subprocess.Popen(
                ["zstd", f"-{zstd_level}", f"-T{zstd_threads}", "-q", "-c"],
                stdin=subprocess.PIPE,
                stdout=f_out,
            )
            assert proc.stdin is not None
            try:
                proc.stdin.write(hdr)
                proc.stdin.write(meta_bytes)
                proc.stdin.write(struct.pack("<4s3I", INKQ_MAGIC, 1, group_size, 0))

                visit_bytes = L * E * 2
                for _v in range(nv):
                    raw_v = f_in.read(visit_bytes)
                    if len(raw_v) != visit_bytes:
                        raise EOFError(f"truncated h_k in {src_bin}")
                    x = np.frombuffer(raw_v, dtype=np.float16).astype(np.float32).reshape(L, ng, group_size)
                    sc = np.maximum(np.max(np.abs(x), axis=-1, keepdims=True) / 127.0, 1e-7)
                    sc_f16 = sc.astype(np.float16)
                    # Quantize against the f16-rounded scale for best reconstruction accuracy
                    q = np.clip(np.rint(x / sc_f16.astype(np.float32)), -127, 127).astype(np.int8)
                    proc.stdin.write(q.tobytes())
                    proc.stdin.write(sc_f16.tobytes())

                # Copy lossless tail (h_q, q_scaled, r_scaled, relbias, sink, k_exact)
                while True:
                    chunk = f_in.read(16 * 1024 * 1024)
                    if not chunk:
                        break
                    proc.stdin.write(chunk)
                proc.stdin.close()
            except Exception:
                proc.kill()
                proc.wait()
                tmp_dst.unlink(missing_ok=True)
                raise

            rc = proc.wait()
            if rc != 0:
                tmp_dst.unlink(missing_ok=True)
                raise RuntimeError(f"zstd failed with rc={rc}")
            f_out.flush()
            _fadvise_dontneed(f_out.fileno())

    os.replace(tmp_dst, dst_qshard)
    return dst_qshard.stat().st_size


def decompress_shard_q8(src_qshard: Path, dst_bin: Path, zstd_threads: int = 4) -> int:
    """Decompress a .qshard.zst back into a standard INKT shard.bin. Returns output size."""
    tmp_dst = dst_bin.with_suffix(dst_bin.suffix + ".tmp")
    proc = subprocess.Popen(
        ["zstd", "-d", f"-T{zstd_threads}", "-q", "-c", str(src_qshard)],
        stdout=subprocess.PIPE,
    )
    assert proc.stdout is not None

    def _read_exact(n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = proc.stdout.read(n - len(buf))
            if not chunk:
                raise EOFError(f"unexpected EOF decompressing {src_qshard}")
            buf.extend(chunk)
        return bytes(buf)

    try:
        with tmp_dst.open("wb") as f_out:
            hdr = _read_exact(64)
            if hdr[:4] != b"INKT":
                raise ValueError(f"{src_qshard} inner header is not INKT")
            _, _ver, nv, L, M, E, _NH, _NKV, _HD, _NREL, _EXT, _is_kv8 = struct.unpack("<4s11I", hdr[:48])
            meta_bytes = _read_exact(nv * 4 + M * 4)
            qhdr = _read_exact(16)
            qmagic, qver, group_size, _ = struct.unpack("<4s3I", qhdr)
            if qmagic != INKQ_MAGIC or qver != 1:
                raise ValueError(f"unsupported INKQ header: {qmagic!r} v{qver}")
            ng = E // group_size

            f_out.write(hdr)
            f_out.write(meta_bytes)

            q_bytes = L * E
            sc_bytes = L * ng * 2
            for _v in range(nv):
                q = np.frombuffer(_read_exact(q_bytes), dtype=np.int8).reshape(L, ng, group_size)
                sc = np.frombuffer(_read_exact(sc_bytes), dtype=np.float16).reshape(L, ng, 1)
                rec = (q.astype(np.float32) * sc.astype(np.float32)).astype(np.float16)
                f_out.write(rec.tobytes())

            while True:
                chunk = proc.stdout.read(16 * 1024 * 1024)
                if not chunk:
                    break
                f_out.write(chunk)
            f_out.flush()
            _fadvise_dontneed(f_out.fileno())
    except Exception:
        proc.kill()
        proc.wait()
        tmp_dst.unlink(missing_ok=True)
        raise

    rc = proc.wait()
    if rc != 0:
        tmp_dst.unlink(missing_ok=True)
        raise RuntimeError(f"zstd -d failed with rc={rc}")
    os.replace(tmp_dst, dst_bin)
    return dst_bin.stat().st_size


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] not in ("compress", "decompress"):
        print("usage: shard_compress.py <compress|decompress> <src> <dst>", file=sys.stderr)
        sys.exit(2)
    cmd, src, dst = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    if cmd == "compress":
        out_sz = compress_shard_q8(src, dst)
        print(f"compressed {src.stat().st_size/1e9:.2f} GB -> {out_sz/1e9:.2f} GB ({src.stat().st_size/out_sz:.2f}x)")
    else:
        out_sz = decompress_shard_q8(src, dst)
        print(f"decompressed {src.stat().st_size/1e9:.2f} GB -> {out_sz/1e9:.2f} GB")

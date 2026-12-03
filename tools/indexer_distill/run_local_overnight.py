"""Overnight local Lightning Indexer distillation on 1x RX 9070 XT + 24-core CPU.

Pipelined architecture (zero SSD bloat, 100% GPU-saturated):
  - GPU producer thread runs `./target/release/inkspren` with `INK_INDEXER_TAP_DIR`
    writing exact dense KV8 teacher shards (32k-90k tokens!) into double-buffered
    `/dev/shm/ink_tap_overnight/buf_{0,1}/shard.bin`.
  - CPU consumer (main thread) trains `InklingLightningIndexer` (5.97M params)
    on 20 CPU threads using exact teacher attention KL + page-aux KL, deletes
    each `/dev/shm` shard immediately after stepping, and periodically evaluates
    on 4 held-out validation shards (including real 50k-85k `openai/mrcr` 8-needle
    prompts!) while saving `.safetensors` checkpoints.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import queue
import random
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Iterator, List, Tuple

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from data import NEEDLE_TEMPLATES, _ordinal, generate_multi_needle_doc
from model import (
    INKLING_FULL_SLOTS,
    INKLING_FULL_VISITS,
    INKLING_HIDDEN_SIZE,
    IndexerConfig,
    InklingLightningIndexer,
    compute_recall_metrics,
)
from shard_io import load_tap_shard
from shard_compress import compress_shard_q8
from train import kl_loss_from_logits


# ---------------------------------------------------------------------------
# Held-out validation & curated long-context training document generators
# ---------------------------------------------------------------------------


def load_local_mrcr_val_docs(max_docs: int = 2) -> List[Tuple[str, str]]:
    """Pull real 45k-82k-token 8-needle MRCR v2 prompts from local HF cache."""
    cache_root = Path.home() / ".cache/huggingface/hub/datasets--openai--mrcr/snapshots"
    if not cache_root.exists():
        return []
    parquets = sorted(cache_root.rglob("*.parquet"))
    if not parquets:
        return []
    try:
        import pyarrow.parquet as pq
    except ImportError:
        return []

    out: List[Tuple[str, str]] = []
    for pf in parquets:
        table = pq.read_table(pf, columns=["prompt", "n_needles"])
        prompts = table["prompt"].to_pylist()
        needles = table["n_needles"].to_pylist()
        for idx, (p_raw, nn) in enumerate(zip(prompts, needles)):
            if nn != 8:
                continue
            # Convert JSON chat list to clean flat prompt text
            try:
                msgs = json.loads(p_raw) if isinstance(p_raw, str) else p_raw
                text = "\n\n".join(
                    f"{m.get('role', 'user').upper()}:\n{m.get('content', '')}"
                    for m in msgs
                )
            except Exception:
                text = str(p_raw)
            # Pick examples in ~45k-80k token range (~180k-320k chars) -> 100% exact dense!
            if 170_000 <= len(text) <= 320_000:
                out.append((f"val_mrcr8_{idx}", text))
                if len(out) >= max_docs:
                    return out
    return out


class LocalCodePool:
    """Packs real Rust / HIP / Python / C++ source files into repo-level contexts."""

    def __init__(self, seed: int = 123) -> None:
        self.rng = random.Random(seed)
        roots = [
            Path("/home/orual/Projects/erisinky/crates"),
            Path("/home/orual/Projects/erisinky/tools"),
            Path("/home/orual/Projects/erisinky/benchmarks"),
        ]
        exts = {".rs", ".hip", ".h", ".cuh", ".py", ".md", ".toml"}
        self.files: List[Path] = []
        for r in roots:
            if r.exists():
                for p in r.rglob("*"):
                    if p.is_file() and p.suffix in exts and "target" not in p.parts:
                        if 200 <= p.stat().st_size <= 250_000:
                            self.files.append(p)
        # Also include Python stdlib modules for broader real-code diversity
        stdlib = Path(os.__file__).resolve().parent
        if stdlib.exists():
            for p in stdlib.glob("*.py"):
                if 500 <= p.stat().st_size <= 150_000:
                    self.files.append(p)
        self.files.sort()

    def sample_doc(self, target_chars: int) -> str:
        if not self.files:
            return generate_multi_needle_doc(self.rng, target_chars=target_chars)["text"]
        parts: List[str] = []
        total = 0
        shuffled = self.files[:]
        self.rng.shuffle(shuffled)
        for p in shuffled:
            try:
                content = p.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                continue
            block = f"=== FILE: {p.name} ===\n{content}\n\n"
            parts.append(block)
            total += len(block)
            if total >= target_chars:
                break
        return "".join(parts)[:target_chars]


class LocalPolytokenPool:
    """Samples multi-turn agent/tool transcripts from ~/.local/share/polytoken/sessions/*/log.jsonl."""

    def __init__(self, seed: int = 101) -> None:
        self.rng = random.Random(seed)
        self.files: List[Path] = []
        root = Path.home() / ".local/share/polytoken/sessions"
        if root.exists():
            for d in sorted(root.iterdir()):
                p = d / "log.jsonl"
                try:
                    if p.is_file() and p.stat().st_size >= 50_000:
                        self.files.append(p)
                except OSError:
                    continue

    @staticmethod
    def _format_event(obj: dict) -> str:
        t = obj.get("type")
        if t == "user":
            c = str(obj.get("content") or "").strip()
            return f"[USER]\n{c}" if c else ""
        if t == "assistant":
            out: List[str] = []
            for blk in obj.get("blocks") or []:
                if not isinstance(blk, dict):
                    continue
                bt = blk.get("type") or ""
                if bt == "text":
                    txt = str(blk.get("text") or "").strip()
                    if txt:
                        out.append(txt)
                elif bt == "thinking":
                    txt = str(blk.get("thinking") or blk.get("text") or "").strip()
                    if txt:
                        out.append(f"[THINKING]\n{txt}")
                elif bt == "tool_use":
                    name = blk.get("name") or "tool"
                    inp = json.dumps(blk.get("input", {}), ensure_ascii=False)
                    out.append(f"[TOOL_USE: {name}]\n{inp}")
                else:
                    txt = str(blk.get("text") or blk.get("content") or "").strip()
                    if txt:
                        out.append(txt)
            return f"[ASSISTANT]\n" + "\n".join(out) if out else ""
        if t == "tool_result":
            out = []
            for res in obj.get("results") or []:
                if not isinstance(res, dict):
                    continue
                c = res.get("content")
                if isinstance(c, list):
                    c = "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in c)
                txt = str(c or "").strip()
                if txt:
                    out.append(txt)
            return "[TOOL_RESULT]\n" + "\n".join(out) if out else ""
        return ""

    def sample_doc(self, target_chars: int) -> str | None:
        if not self.files:
            return None
        for _ in range(8):
            p = self.rng.choice(self.files)
            turns: List[str] = []
            try:
                with p.open("r", encoding="utf-8", errors="ignore") as f:
                    for line in f:
                        try:
                            obj = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(obj, dict):
                            s = self._format_event(obj)
                            if s:
                                turns.append(s)
            except OSError:
                continue
            if not turns:
                continue
            full = "\n\n".join(turns)
            if len(full) < 8_000:
                continue
            if len(full) <= target_chars:
                return full
            # Random contiguous window so large multi-MB sessions yield diverse slices
            max_start = len(full) - target_chars
            start = self.rng.randint(0, max_start)
            nl = full.find("\n\n", start)
            if 0 <= nl - start < 4096:
                start = nl + 2
            return full[start : start + target_chars]
        return None


class HFTextStream:
    """Resilient streaming iterator over a HuggingFace dataset."""

    def __init__(self, dataset_name: str, config: str | None, split: str = "train", text_field: str = "text") -> None:
        self.dataset_name = dataset_name
        self.config = config
        self.split = split
        self.text_field = text_field
        self._iter = None
        self.disabled = False

    def _connect(self) -> None:
        from datasets import load_dataset

        kwargs = {"split": self.split, "streaming": True}
        ds = (
            load_dataset(self.dataset_name, self.config, **kwargs)
            if self.config
            else load_dataset(self.dataset_name, **kwargs)
        )
        self._iter = iter(ds)

    def next_text(self, target_chars: int, min_piece: int = 2000) -> str | None:
        if self.disabled:
            return None
        try:
            if self._iter is None:
                self._connect()
            parts: List[str] = []
            total = 0
            attempts = 0
            while total < target_chars and attempts < 400:
                attempts += 1
                try:
                    row = next(self._iter)
                except StopIteration:
                    self._connect()
                    row = next(self._iter)
                txt = row.get(self.text_field) or ""
                if not isinstance(txt, str) or len(txt) < min_piece:
                    continue
                parts.append(txt)
                total += len(txt) + 2
            if not parts:
                return None
            return "\n\n".join(parts)[:target_chars]
        except Exception as exc:
            print(f"[data] HF stream {self.dataset_name} error ({exc}); will retry/fallback", flush=True)
            self._iter = None
            return None


class HFAgentTraceStream:
    """Streaming iterator over HuggingFace multi-turn agent/tool-use trajectories."""

    def __init__(self, dataset_name: str, split: str, kind: str) -> None:
        self.dataset_name = dataset_name
        self.split = split
        self.kind = kind  # "swe_smith" | "nebius_swe"
        self._iter = None

    def _connect(self) -> None:
        from datasets import load_dataset

        ds = load_dataset(self.dataset_name, split=self.split, streaming=True)
        self._iter = iter(ds)

    def _format_row(self, row: dict) -> str:
        lines: List[str] = []
        if self.kind == "swe_smith":
            raw = row.get("messages")
            msgs = json.loads(raw) if isinstance(raw, str) else (raw or [])
            inst = row.get("instance_id") or ""
            if inst:
                lines.append(f"=== AGENT SESSION: {inst} ===")
            for m in msgs:
                if not isinstance(m, dict):
                    continue
                role = str(m.get("role") or "unknown").upper()
                content = m.get("content")
                if isinstance(content, list):
                    content = "\n".join(
                        str(c.get("text", c)) if isinstance(c, dict) else str(c)
                        for c in content
                    )
                text = str(content or "").strip()
                tcs = m.get("tool_calls")
                if tcs:
                    tc_str = json.dumps(tcs, ensure_ascii=False)
                    text = f"{text}\n[TOOL_CALLS] {tc_str}".strip()
                if text:
                    lines.append(f"[{role}]\n{text}")
        elif self.kind == "nebius_swe":
            inst = row.get("instance_id") or ""
            if inst:
                lines.append(f"=== SWE-AGENT SESSION: {inst} ===")
            traj = row.get("trajectory") or []
            for turn in traj:
                if not isinstance(turn, dict):
                    continue
                role = str(turn.get("role") or "unknown").upper()
                text = str(turn.get("text") or turn.get("system_prompt") or "").strip()
                if text:
                    lines.append(f"[{role}]\n{text}")
        return "\n\n".join(lines)

    def next_text(self, target_chars: int, min_piece: int = 8000) -> str | None:
        try:
            if self._iter is None:
                self._connect()
            parts: List[str] = []
            total = 0
            attempts = 0
            while total < target_chars and attempts < 80:
                attempts += 1
                try:
                    row = next(self._iter)
                except StopIteration:
                    self._connect()
                    row = next(self._iter)
                txt = self._format_row(row)
                if len(txt) < min_piece:
                    continue
                parts.append(txt)
                total += len(txt) + 4
            if not parts:
                return None
            return "\n\n".join(parts)[:target_chars]
        except Exception as exc:
            print(f"[data] HF agent stream {self.dataset_name} error ({exc}); will retry/fallback", flush=True)
            self._iter = None
            return None


def make_natural_multi_needle(
    rng: random.Random, background_text: str, target_chars: int, n_needles: int = 8
) -> str:
    """Embed n_needles + structurally identical distractors inside REAL prose/code."""
    kind, tmpl, q_tmpl = rng.choice(NEEDLE_TEMPLATES)
    tag = f"{rng.choice(['alpha', 'beta', 'delta', 'gamma', 'omega', 'sigma', 'kappa', 'zeta'])}_{rng.randint(10, 99)}"
    distractor_tags = [f"other_{rng.randint(100, 999)}" for _ in range(12)]

    bg = background_text[:target_chars]
    # Split background into ~80-160 chunks
    n_slots = max(n_needles * 8, min(160, len(bg) // 1800))
    step = max(1, len(bg) // n_slots)
    slices = [bg[i * step : (i + 1) * step] for i in range(n_slots)]

    needle_positions = sorted(rng.sample(range(1, n_slots - 1), min(n_needles, n_slots - 2)))
    needle_map = {pos: idx + 1 for idx, pos in enumerate(needle_positions)}

    out: List[str] = []
    for slot, chunk in enumerate(slices):
        out.append(chunk)
        if slot in needle_map:
            idx = needle_map[slot]
            rev = "".join(rng.choices("abcdef0123456789", k=8))
            out.append(
                "\n\n"
                + tmpl.format(
                    tag=tag,
                    idx=idx,
                    val=rng.randint(100, 9999),
                    rev=rev,
                    port=rng.randint(8000, 9999),
                    day=rng.randint(1, 28),
                    hour=rng.randint(0, 23),
                )
                + "\n\n"
            )
        elif rng.random() < 0.22:
            dtag = rng.choice(distractor_tags)
            rev = "".join(rng.choices("abcdef0123456789", k=8))
            out.append(
                "\n\n"
                + tmpl.format(
                    tag=dtag,
                    idx=rng.randint(1, 12),
                    val=rng.randint(100, 9999),
                    rev=rev,
                    port=rng.randint(8000, 9999),
                    day=rng.randint(1, 28),
                    hour=rng.randint(0, 23),
                )
                + "\n\n"
            )

    target_k = rng.randint(1, len(needle_positions))
    query = q_tmpl.format(tag=tag, ord=_ordinal(target_k))
    return ("".join(out))[: target_chars - 512] + f"\n\nUser Question: {query}\nAnswer:"


class OvernightCorpus:
    """Produces diverse 32k-90k-token docs mixing PG19 books, FineWeb-Edu, real code, and multi-needle."""

    def __init__(self, seed: int = 42, ctx_scale: float = 1.0) -> None:
        self.rng = random.Random(seed)
        self.pg19 = HFTextStream("emozilla/pg19", None, "train", "text")
        self.fineweb = HFTextStream("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text")
        self.swe_smith = HFAgentTraceStream("SWE-bench/SWE-smith-trajectories", "tool", "swe_smith")
        self.nebius_swe = HFAgentTraceStream("nebius/swe-agent-trajectories", "train", "nebius_swe")
        self.local_sessions = LocalPolytokenPool(seed=seed + 13)
        self.code = LocalCodePool(seed=seed + 7)
        # Target char counts (~4 chars/token -> 32k, 48k, 64k, 80k, 88k tokens at ctx_scale=1.0)
        self.char_buckets = [int(c * ctx_scale) for c in (128_000, 192_000, 256_000, 310_000, 345_000)]
        self.char_weights = [0.15, 0.20, 0.35, 0.20, 0.10]

    def build_validation_docs(self) -> List[Tuple[str, str]]:
        val_docs: List[Tuple[str, str]] = []
        mrcr = load_local_mrcr_val_docs(max_docs=2)
        val_docs.extend(mrcr)
        pg19_val = self.pg19.next_text(256_000, min_piece=20_000)
        if pg19_val:
            val_docs.append(("val_pg19_64k", pg19_val))
        code_bg = self.code.sample_doc(240_000)
        val_docs.append(
            ("val_synth_needle_64k", make_natural_multi_needle(random.Random(999), code_bg, 240_000, n_needles=8))
        )
        return val_docs

    def next_train_doc(self, step_idx: int) -> Tuple[str, str]:
        target_chars = self.rng.choices(self.char_buckets, weights=self.char_weights, k=1)[0]
        r = self.rng.random()
        header = f"[DOC #{step_idx:05d}]\n"

        if r < 0.15:
            txt = self.local_sessions.sample_doc(target_chars)
            if txt:
                return "local_sess", header + txt
        if r < 0.30:
            txt = self.swe_smith.next_text(target_chars, min_piece=8_000)
            if txt:
                return "swe_smith", header + txt
        if r < 0.40:
            txt = self.nebius_swe.next_text(target_chars, min_piece=8_000)
            if txt:
                return "nebius_swe", header + txt
        if r < 0.58:
            txt = self.pg19.next_text(target_chars, min_piece=16_000)
            if txt:
                return "pg19_book", header + txt
        if r < 0.75:
            txt = self.fineweb.next_text(target_chars, min_piece=2_000)
            if txt:
                return "fineweb_edu", header + txt
        if r < 0.85:
            return "codepack", header + self.code.sample_doc(target_chars)

        # 15%: multi-needle embedded in REAL prose/code background!
        bg = self.fineweb.next_text(target_chars, min_piece=2_000) or self.code.sample_doc(target_chars)
        n_needles = self.rng.choice([4, 8, 8, 12, 16])
        return f"needle_{n_needles}", header + make_natural_multi_needle(self.rng, bg, target_chars, n_needles=n_needles)


# ---------------------------------------------------------------------------
# Inkspren extraction helper
# ---------------------------------------------------------------------------


def extract_shard(
    inkspren_bin: Path,
    prompt_text: str,
    out_dir: Path,
    num_queries: int,
    model_path: Path | None = None,
    extract_gpu: str | None = None,
) -> Tuple[Path, float, int]:
    """Run inkspren with INK_INDEXER_TAP_DIR to produce exact dense KV8 shard.bin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_path = out_dir / "shard.bin"
    if shard_path.exists():
        shard_path.unlink()
    prompt_path = out_dir / "prompt.txt"
    prompt_path.write_text(prompt_text, encoding="utf-8", errors="ignore")

    env = os.environ.copy()
    env["INK_INDEXER_TAP_DIR"] = str(out_dir)
    env["INK_INDEXER_TAP_QUERIES"] = str(num_queries)
    if extract_gpu is not None:
        env["HIP_VISIBLE_DEVICES"] = extract_gpu
        env.pop("ROCR_VISIBLE_DEVICES", None)

    cmd = [str(inkspren_bin)]
    if model_path is not None:
        cmd.extend(["--model", str(model_path)])
    cmd.extend([
        "--raw",
        "--quiet",
        "--max-tokens",
        "1",
        "--file",
        str(prompt_path),
        "run",
    ])
    t0 = time.monotonic()
    res = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
    )
    dt = time.monotonic() - t0
    try:
        prompt_path.unlink()
    except OSError:
        pass

    if res.returncode != 0 or not shard_path.exists():
        tail = "\n".join(res.stderr.splitlines()[-12:])
        raise RuntimeError(f"inkspren extract failed (rc={res.returncode}, {dt:.1f}s):\n{tail}")

    seq_len = 0
    for line in res.stderr.splitlines():
        if "[indexer-tap] wrote" in line and "L=" in line:
            try:
                seq_len = int(line.split("L=")[1].split(",")[0])
            except Exception:
                pass
    return shard_path, dt, seq_len


class PersistentTapServer:
    """Keeps one `inkspren serve` alive so 11.2 GiB IQ3 weights upload ONCE instead of every step."""

    def __init__(
        self,
        inkspren_bin: Path,
        live_dir: Path,
        num_queries: int,
        model_path: Path | None = None,
        extract_gpu: str | None = None,
    ) -> None:
        self.inkspren_bin = inkspren_bin
        self.live_dir = live_dir
        self.num_queries = num_queries
        self.model_path = model_path
        self.extract_gpu = extract_gpu
        self.proc: subprocess.Popen | None = None
        self.port: int = 0
        self.start()

    def _free_port(self) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])

    def start(self) -> None:
        self.stop()
        self.live_dir.mkdir(parents=True, exist_ok=True)
        self.port = self._free_port()
        env = os.environ.copy()
        env["INK_INDEXER_TAP_DIR"] = str(self.live_dir)
        env["INK_INDEXER_TAP_QUERIES"] = str(self.num_queries)
        if self.extract_gpu is not None:
            env["HIP_VISIBLE_DEVICES"] = self.extract_gpu
            env.pop("ROCR_VISIBLE_DEVICES", None)

        cmd = [str(self.inkspren_bin)]
        if self.model_path is not None:
            cmd.extend(["--model", str(self.model_path)])
        cmd.extend([
            "--kv8",
            "--drafter", "off",
            "--active-requests", "1",
            "--active-kv-mib", "6144",
            "--parking-ram-mib", "0",
            "--port", str(self.port),
            "serve",
        ])
        t0 = time.monotonic()
        serve_log = open(self.live_dir.parent / "serve.log", "wb")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=serve_log,
        )
        # Wait for TCP port to accept connections (model load takes ~2-16s once)
        deadline = time.monotonic() + 180.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"persistent inkspren serve exited early (rc={self.proc.returncode})")
            try:
                with socket.create_connection(("127.0.0.1", self.port), timeout=0.5):
                    print(f"[tap-server] persistent inkspren serve ready on :{self.port} in {time.monotonic()-t0:.1f}s", flush=True)
                    return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError("timed out waiting for persistent inkspren serve")

    def extract(self, prompt_text: str, out_dir: Path) -> Tuple[Path, float, int]:
        if self.proc is None or self.proc.poll() is not None:
            self.start()
        out_dir.mkdir(parents=True, exist_ok=True)
        live_shard = self.live_dir / "shard.bin"
        dst_shard = out_dir / "shard.bin"
        for p in (live_shard, dst_shard):
            if p.exists():
                p.unlink()

        # Avoid inkspren-serve's reserved special-token guard on raw web/code text.
        safe_prompt = prompt_text.replace("<|", "< |")
        payload = json.dumps({
            "model": "inkling-2-mini",
            "max_tokens": 1,
            "temperature": 0.0,
            "messages": [{"role": "user", "content": safe_prompt}],
        }).encode("utf-8")
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}/v1/messages",
            data=payload,
            headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
            method="POST",
        )
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                body = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="replace")[:300]
            except Exception:
                pass
            raise RuntimeError(f"HTTP {e.code} {e.reason}: {err_body}") from e
        dt = time.monotonic() - t0
        if not live_shard.exists():
            raise RuntimeError(f"persistent serve did not write {live_shard} (dt={dt:.1f}s)")
        os.replace(live_shard, dst_shard)
        seq_len = int(body.get("usage", {}).get("input_tokens", 0))
        return dst_shard, dt, seq_len

    def stop(self) -> None:
        if self.proc is not None:
            try:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=5)
                except Exception:
                    pass
            self.proc = None


# ---------------------------------------------------------------------------
# Validation & Main Pipelined Training Loop
# ---------------------------------------------------------------------------


@torch.no_grad()
def evaluate_validation(
    model: InklingLightningIndexer,
    val_shards: List[Tuple[str, Path]],
    *,
    quantize: bool = True,
    device: torch.device = torch.device("cpu"),
) -> dict:
    model.eval()
    all_kl, mrcr_p24, mrcr_p64, mrcr_t512, mrcr_t2048 = [], [], [], [], []
    other_p24, other_p64 = [], []

    for name, spath in val_shards:
        with load_tap_shard(spath) as s:
            for v in range(s.num_visits):
                h_k, h_q, q_pos, target_p = s.visit_tensors(v)
                if device.type != "cpu":
                    h_k = h_k.to(device, non_blocking=True)
                    h_q = h_q.to(device, non_blocking=True)
                    q_pos = q_pos.to(device, non_blocking=True)
                    target_p = target_p.to(device, non_blocking=True)
                logits = model.forward_visit(v, h_k, q_pos, h_q=h_q, quantize=quantize)
                kl = kl_loss_from_logits(logits, target_p, page_aux_weight=0.0).item()
                rec = compute_recall_metrics(logits, target_p)
                all_kl.append(kl)
                if "mrcr" in name:
                    mrcr_p24.append(rec["recall_page@24"])
                    mrcr_p64.append(rec["recall_page@64"])
                    mrcr_t512.append(rec["recall_tok@512"])
                    mrcr_t2048.append(rec["recall_tok@2048"])
                else:
                    other_p24.append(rec["recall_page@24"])
                    other_p64.append(rec["recall_page@64"])
                del h_k, h_q, q_pos, target_p, logits
    if device.type == "cuda":
        torch.cuda.empty_cache()
    model.train()

    def mean(xs: List[float]) -> float:
        return sum(xs) / max(len(xs), 1)

    return {
        "val_kl": mean(all_kl),
        "mrcr_p24": mean(mrcr_p24) if mrcr_p24 else mean(other_p24),
        "mrcr_p64": mean(mrcr_p64) if mrcr_p64 else mean(other_p64),
        "mrcr_t512": mean(mrcr_t512),
        "mrcr_t2048": mean(mrcr_t2048),
        "other_p24": mean(other_p24),
        "other_p64": mean(other_p64),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Overnight local Lightning Indexer distillation")
    ap.add_argument("--inkspren", type=Path, default=Path("./target/release/inkspren"))
    ap.add_argument("--model", type=Path, default=None, help="Optional GGUF model path for inkspren")
    ap.add_argument("--out-dir", type=Path, default=Path("tools/indexer_distill/checkpoints"))
    ap.add_argument("--shm-dir", type=Path, default=Path("/dev/shm/ink_tap_overnight"))
    ap.add_argument("--steps", type=int, default=800, help="Total training docs (~60k tok each -> ~48M tok)")
    ap.add_argument("--queries", type=int, default=192, help="Sampled query positions per doc")
    ap.add_argument("--num-heads", type=int, default=8, help="Indexer heads H_I (default 8)")
    ap.add_argument("--head-dim", type=int, default=128, help="Indexer head dim d_I (default 128)")
    ap.add_argument("--ctx-scale", type=float, default=1.0, help="Scale factor on doc char buckets (e.g. 1.45 on 24GB L4)")
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--extract-gpu", type=str, default=None, help="Optional HIP/ROCR GPU index for inkspren extraction (enables dual-GPU overlap)")
    ap.add_argument("--persistent-serve", action="store_true", help="Keep one inkspren serve alive so weights upload only once")
    ap.add_argument("--lr", type=float, default=4.0e-4)
    ap.add_argument("--qat-start-frac", type=float, default=0.45)
    ap.add_argument("--page-aux-weight", type=float, default=0.30)
    ap.add_argument("--val-every", type=int, default=20)
    ap.add_argument("--cpu-threads", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", action="store_true", help="Resume from trainer_state.pt if present")
    ap.add_argument("--save-shards-dir", type=str, default=None, help="Optional disk dir(s) to archive raw teacher shard.bin files: PATH or PATH1:GB1,PATH2:GB2")
    ap.add_argument("--save-shards-max-gb", type=float, default=200.0, help="Default max GB if not specified per-dir in --save-shards-dir")
    args = ap.parse_args()

    device = torch.device(args.device)
    torch.set_num_threads(args.cpu_threads)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.shm_dir.mkdir(parents=True, exist_ok=True)

    cfg = IndexerConfig(
        hidden_size=INKLING_HIDDEN_SIZE,
        num_visits=INKLING_FULL_VISITS,
        num_heads=args.num_heads,
        head_dim=args.head_dim,
    )
    model = InklingLightningIndexer(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))

    start_step = 0
    best_p24 = -1.0
    total_tokens = 0
    state_path = args.out_dir / "trainer_state.pt"
    if args.resume and state_path.exists():
        st = torch.load(state_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start_step = int(st.get("step", 0))
        best_p24 = float(st.get("best_p24", -1.0))
        total_tokens = int(st.get("total_tokens", 0))
        print(f"[overnight] resumed at step={start_step} total_tokens={total_tokens:,} best_p24={best_p24:.4f}", flush=True)

    print(
        f"[overnight] InklingLightningIndexer params={model.param_count():,} "
        f"(H_I={cfg.num_heads}, d_I={cfg.head_dim}) slots={INKLING_FULL_SLOTS} "
        f"device={device} ctx_scale={args.ctx_scale} steps={args.steps} queries={args.queries}",
        flush=True,
    )

    corpus = OvernightCorpus(seed=args.seed + start_step, ctx_scale=args.ctx_scale)
    tap_server: PersistentTapServer | None = None
    if args.persistent_serve:
        tap_server = PersistentTapServer(
            args.inkspren,
            args.shm_dir / "live",
            args.queries,
            model_path=args.model,
            extract_gpu=args.extract_gpu,
        )

    def do_extract(text: str, out_dir: Path) -> Tuple[Path, float, int]:
        if tap_server is not None:
            return tap_server.extract(text, out_dir)
        return extract_shard(
            args.inkspren, text, out_dir, args.queries,
            model_path=args.model, extract_gpu=args.extract_gpu,
        )

    # 0. Parse optional multi-target shard archiver: PATH or PATH:GB or PATH:GB:q8 (comma-separated)
    archive_q: queue.Queue = queue.Queue(maxsize=4)
    archive_targets: List[List] = []  # [[Path, used_bytes, max_bytes, mode], ...]  mode in ("raw", "q8")
    if args.save_shards_dir:
        for spec in args.save_shards_dir.split(","):
            spec = spec.strip()
            if not spec:
                continue
            parts = spec.split(":")
            t_dir = Path(parts[0])
            t_max = int(float(parts[1]) * 1e9) if len(parts) >= 2 and parts[1] else int(args.save_shards_max_gb * 1e9)
            t_mode = parts[2].lower() if len(parts) >= 3 and parts[2] else "raw"
            if t_mode not in ("raw", "q8"):
                raise ValueError(f"Unknown archive mode {t_mode!r} in {spec!r} (expected 'raw' or 'q8')")
            t_dir.mkdir(parents=True, exist_ok=True)
            used = 0
            for p in list(t_dir.rglob("*.bin")) + list(t_dir.rglob("*.qshard.zst")):
                try:
                    used += p.stat().st_size
                except OSError:
                    pass
            archive_targets.append([t_dir, used, t_max, t_mode])

    def _copy_no_cache(src_p: Path, dst_p: Path) -> None:
        """Copy file to disk and drop its page cache immediately so /dev/shm never swaps."""
        tmp_p = dst_p.with_suffix(".bin.tmp")
        with src_p.open("rb") as f_in, tmp_p.open("wb") as f_out:
            while True:
                chunk = f_in.read(16 * 1024 * 1024)
                if not chunk:
                    break
                f_out.write(chunk)
            f_out.flush()
            try:
                os.fsync(f_out.fileno())
                os.posix_fadvise(f_out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass
        os.replace(tmp_p, dst_p)

    # 1. Extract or reuse held-out validation shards (prefer NVMe archive val/ over /dev/shm to save 12 GB RAM)
    val_dir = args.shm_dir / "val"
    val_docs = corpus.build_validation_docs()
    val_shards: List[Tuple[str, Path]] = []
    print(f"[overnight] preparing {len(val_docs)} held-out validation shards...", flush=True)
    for name, text in val_docs:
        nvme_val = (archive_targets[0][0] / "val" / f"{name}.bin") if archive_targets else None
        vdir = val_dir / name
        spath = vdir / "shard.bin"
        if nvme_val is not None and nvme_val.exists():
            val_shards.append((name, nvme_val))
            print(f"  [val] reused NVMe {name} ({nvme_val.stat().st_size / 1e9:.2f} GB)", flush=True)
        elif spath.exists():
            if nvme_val is not None:
                nvme_val.parent.mkdir(parents=True, exist_ok=True)
                _copy_no_cache(spath, nvme_val)
                archive_targets[0][1] += nvme_val.stat().st_size
                val_shards.append((name, nvme_val))
                print(f"  [val] migrated {name} to NVMe ({nvme_val.stat().st_size / 1e9:.2f} GB)", flush=True)
            else:
                val_shards.append((name, spath))
                print(f"  [val] reused existing {name} ({spath.stat().st_size / 1e9:.2f} GB)", flush=True)
        else:
            spath, dt, L = do_extract(text, vdir)
            if nvme_val is not None:
                nvme_val.parent.mkdir(parents=True, exist_ok=True)
                _copy_no_cache(spath, nvme_val)
                spath.unlink(missing_ok=True)
                archive_targets[0][1] += nvme_val.stat().st_size
                val_shards.append((name, nvme_val))
                print(f"  [val] extracted {name} -> NVMe: L={L} in {dt:.1f}s ({nvme_val.stat().st_size / 1e9:.2f} GB)", flush=True)
            else:
                val_shards.append((name, spath))
                print(f"  [val] extracted {name}: L={L} in {dt:.1f}s ({spath.stat().st_size / 1e9:.2f} GB)", flush=True)

    # Initial baseline validation before training
    init_val = evaluate_validation(model, val_shards, quantize=True, device=device)
    print(
        f"[val step={start_step:04d}] kl={init_val['val_kl']:.4f} "
        f"mrcr_p24={init_val['mrcr_p24']:.3f} mrcr_p64={init_val['mrcr_p64']:.3f} "
        f"mrcr_t512={init_val['mrcr_t512']:.3f} mrcr_t2048={init_val['mrcr_t2048']:.3f} "
        f"other_p24={init_val['other_p24']:.3f}",
        flush=True,
    )

    if archive_targets:
        summary = ", ".join(f"{t[0]}[{t[3]}] ({t[1]/1e9:.1f}/{t[2]/1e9:.0f} GB)" for t in archive_targets)
        print(f"[archive] enabled: {summary}", flush=True)

        def _archiver() -> None:
            while True:
                item = archive_q.get()
                if item is None:
                    break
                src_p, dst_p, mode, tgt = item
                try:
                    if mode == "q8":
                        actual_sz = compress_shard_q8(src_p, dst_p)
                        # Adjust budget tracking from conservative estimate to actual compressed bytes
                        tgt[1] += actual_sz - int(src_p.stat().st_size * 0.48)
                    else:
                        _copy_no_cache(src_p, dst_p)
                except OSError as exc:
                    print(f"[archive] failed to save {dst_p.name}: {exc}", flush=True)
                except Exception as exc:
                    print(f"[archive] compress error for {dst_p.name}: {exc}", flush=True)
                finally:
                    try:
                        src_p.unlink()
                    except OSError:
                        pass

        threading.Thread(target=_archiver, daemon=True).start()

    # 2. Launch double-buffered GPU producer thread
    #    Queue holds (step_idx, source, shard_path, extract_sec, seq_len)
    ready_q: queue.Queue = queue.Queue(maxsize=1)
    # Free-slot tokens ensure producer never overwrites a buffer consumer is still reading!
    # When training on CUDA on the same GPU, use 1 slot so inkspren and PyTorch never contend for VRAM.
    free_slots: queue.Queue = queue.Queue()
    free_slots.put(0)
    if device.type != "cuda" or args.extract_gpu is not None:
        free_slots.put(1)
    stop_event = threading.Event()

    def producer() -> None:
        for s_idx in range(start_step + 1, args.steps + 1):
            if stop_event.is_set():
                break
            buf_id = free_slots.get()
            if stop_event.is_set():
                break
            bdir = args.shm_dir / f"buf_{buf_id}"
            for attempt in range(3):
                try:
                    source, text = corpus.next_train_doc(s_idx)
                    spath, dt, L = do_extract(text, bdir)
                    ready_q.put((s_idx, buf_id, source, spath, dt, L))
                    break
                except Exception as exc:
                    print(f"[producer] step={s_idx} attempt={attempt+1} failed: {exc}", flush=True)
                    if attempt == 2:
                        free_slots.put(buf_id)
        ready_q.put(None)

    prod_thread = threading.Thread(target=producer, daemon=True)
    prod_thread.start()

    warmup = max(20, args.steps // 20)

    def lr_for(step: int) -> float:
        if step <= warmup:
            return args.lr * step / warmup
        prog = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    t_start = time.monotonic()
    log_path = args.out_dir / "train_log.jsonl"

    try:
        while True:
            item = ready_q.get()
            if item is None:
                break
            step, buf_id, source, spath, extract_dt, L = item
            t_cpu0 = time.monotonic()

            lr = lr_for(step)
            for pg in opt.param_groups:
                pg["lr"] = lr
            quantize = step >= int(args.steps * args.qat_start_frac)
            leaky_steps = max(15, args.steps // 20)
            leaky = 0.05 * max(0.0, (leaky_steps + 1 - step) / leaky_steps) if step <= leaky_steps else 0.0

            opt.zero_grad()
            total_loss = 0.0
            with load_tap_shard(spath) as s:
                L = s.seq_len
                for v in range(s.num_visits):
                    h_k, h_q, q_pos, target_p = s.visit_tensors(v)
                    if device.type != "cpu":
                        h_k = h_k.to(device, non_blocking=True)
                        h_q = h_q.to(device, non_blocking=True)
                        q_pos = q_pos.to(device, non_blocking=True)
                        target_p = target_p.to(device, non_blocking=True)
                    logits = model.forward_visit(
                        v, h_k, q_pos, h_q=h_q, quantize=quantize, leaky_slope=leaky
                    )
                    loss = kl_loss_from_logits(
                        logits, target_p, page_aux_weight=args.page_aux_weight
                    ) / s.num_visits
                    loss.backward()
                    total_loss += loss.item()
                    del h_k, h_q, q_pos, target_p, logits, loss

            # Archive or free the /dev/shm shard immediately
            archived = False
            if archive_targets and spath.exists() and not archive_q.full():
                try:
                    sz = spath.stat().st_size
                    for tgt in archive_targets:
                        mode = tgt[3]
                        est_sz = int(sz * 0.48) if mode == "q8" else sz
                        if tgt[1] + est_sz <= tgt[2]:
                            stage = args.shm_dir / f"arch_step{step:04d}.bin"
                            os.replace(spath, stage)
                            ext = ".qshard.zst" if mode == "q8" else ".bin"
                            dst_name = f"step{step:04d}_{source}_L{L}{ext}"
                            archive_q.put((stage, tgt[0] / dst_name, mode, tgt))
                            tgt[1] += est_sz
                            archived = True
                            break
                except OSError:
                    pass
            if not archived:
                try:
                    spath.unlink()
                except OSError:
                    pass

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            if step % args.val_every == 0 or step == args.steps:
                vm = evaluate_validation(model, val_shards, quantize=True, device=device)
            else:
                vm = None

            # Return buffer slot to producer AFTER CUDA memory is freed!
            free_slots.put(buf_id)

            cpu_dt = time.monotonic() - t_cpu0
            total_tokens += L
            elapsed = time.monotonic() - t_start
            steps_done = step - start_step
            eta_h = (elapsed / max(steps_done, 1)) * (args.steps - step) / 3600.0

            print(
                f"[step {step:04d}/{args.steps}] src={source:<11s} L={L:5d} "
                f"loss={total_loss:.4f} lr={lr:.2e} qat={int(quantize)} "
                f"gpu={extract_dt:.1f}s cpu={cpu_dt:.1f}s "
                f"tok={total_tokens/1e6:.2f}M eta={eta_h:.1f}h",
                flush=True,
            )

            rec_entry = {
                "step": step,
                "source": source,
                "seq_len": L,
                "loss": round(total_loss, 5),
                "lr": lr,
                "qat": quantize,
                "gpu_s": round(extract_dt, 2),
                "cpu_s": round(cpu_dt, 2),
                "total_tokens": total_tokens,
            }

            if vm is not None:
                rec_entry["val"] = vm
                print(
                    f"[VAL step={step:04d}] kl={vm['val_kl']:.4f} "
                    f"mrcr_p24={vm['mrcr_p24']:.3f} mrcr_p64={vm['mrcr_p64']:.3f} "
                    f"mrcr_t512={vm['mrcr_t512']:.3f} mrcr_t2048={vm['mrcr_t2048']:.3f} "
                    f"other_p24={vm['other_p24']:.3f}",
                    flush=True,
                )
                model.save_safetensors(args.out_dir / "indexer_latest.safetensors")
                torch.save(
                    {
                        "model": model.state_dict(),
                        "opt": opt.state_dict(),
                        "step": step,
                        "best_p24": max(best_p24, vm["mrcr_p24"]),
                        "total_tokens": total_tokens,
                    },
                    state_path,
                )
                if vm["mrcr_p24"] > best_p24:
                    best_p24 = vm["mrcr_p24"]
                    model.save_safetensors(args.out_dir / "indexer_best.safetensors")
                    print(f"  -> new best indexer_best.safetensors (mrcr_p24={best_p24:.4f})", flush=True)

            with open(log_path, "a", encoding="utf-8") as lf:
                lf.write(json.dumps(rec_entry) + "\n")

    finally:
        stop_event.set()
        if tap_server is not None:
            tap_server.stop()
        shutil.rmtree(args.shm_dir, ignore_errors=True)
        print(f"[overnight] finished. total_tokens={total_tokens:,} best_p24={best_p24:.4f}", flush=True)


if __name__ == "__main__":
    main()

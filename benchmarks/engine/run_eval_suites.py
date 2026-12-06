#!/usr/bin/env python3
"""Resumable overnight evaluation runner for Inkling 2 Mini on local inkspren serve.

Supports public, verifiable benchmark suites cached under ~/.cache/inkspren-bench/:
  - apex_2025     (MathArena/apex_2025, 12 olympiad problems, exact boxed match)
  - aime_2025     (MathArena/aime_2025, 30 problems, exact 0..999 integer match)
  - aime_2026     (MathArena/aime_2026, 30 problems, exact 0..999 integer match)
  - longbench_v2  (zai-org/LongBench-v2, 503 long-context MCQs, A/B/C/D match)

Results are appended incrementally in inkspren.bench.v1 JSONL format to
benchmarks/results/eval_<suite>_<arm>.jsonl and resume cleanly across restarts.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from schema import REPO_ROOT, RESULTS_DIR, append_jsonl, make_record

CACHE_DIR = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "inkspren-bench"

ARMS: dict[str, dict[str, Any]] = {
    "kv8_default": {
        "label": "KV8 default (DFlash2 + loop-escape)",
        "kv_mode": "kv8_auto_sparse",
        "flags": [],
    },
    "fp16_exact": {
        "label": "FP16 exact (--kv-exact)",
        "kv_mode": "fp16_exact",
        "flags": ["--kv-exact"],
    },
    "kv4_sparse": {
        "label": "KV4 sparse (--kv4 sparse)",
        "kv_mode": "kv4_sparse",
        "flags": ["--kv4", "sparse"],
    },
    "kv8_ws3p": {
        "label": "KV8 + WS3P (DFlash2 + loop-escape)",
        "kv_mode": "kv8_auto_sparse",
        "flags": ["--profile", "ws3p"],
    },
    "kv8_tc5": {
        "label": "KV8 + L17-Coda 5.0 (DFlash2 + loop-escape, no WS3P)",
        "kv_mode": "kv8_auto_sparse",
        "flags": ["--patch", "think-compress:5.0"],
    },
    "kv8_ws3p_tc5": {
        "label": "KV8 + WS3P + L17-Coda 5.0 (DFlash2 + loop-escape)",
        "kv_mode": "kv8_auto_sparse",
        "flags": ["--profile", "ws3p", "--patch", "think-compress:5.0"],
    },
    "kv8_wht4_dec128": {
        "label": "KV8 + Wht4Sub16 v_dot4 + dec128 + 12288 cold cache",
        "kv_mode": "kv8_auto_sparse",
        "flags": [],
    },
}


# ---------------------------------------------------------------------------
# Dataset fetchers (cached under ~/.cache/inkspren-bench/, never committed)
# ---------------------------------------------------------------------------

def fetch_hf_rows(dataset: str, config: str = "default", split: str = "train") -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = dataset.replace("/", "__")
    cache_path = CACHE_DIR / f"{slug}_{config}_{split}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    rows: list[dict[str, Any]] = []
    offset = 0
    while True:
        url = (
            f"https://datasets-server.huggingface.co/rows"
            f"?dataset={dataset}&config={config}&split={split}&offset={offset}&length=100"
        )
        with urllib.request.urlopen(url, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        batch = [item["row"] for item in payload.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < 100:
            break

    cache_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    return rows


def fetch_longbench_v2() -> list[dict[str, Any]]:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "longbench_v2_data.json"
    if not cache_path.exists():
        url = "https://huggingface.co/datasets/zai-org/LongBench-v2/resolve/main/data.json"
        print(f"[download] fetching LongBench-v2 (~465 MB) -> {cache_path} ...", flush=True)
        tmp = cache_path.with_suffix(".tmp")
        subprocess.run(["curl", "-fL", "--retry", "3", "-o", str(tmp), url], check=True)
        tmp.rename(cache_path)
    return json.loads(cache_path.read_text(encoding="utf-8"))


def stratified_longbench(rows: list[dict[str, Any]], limit: int, max_chars: int) -> list[dict[str, Any]]:
    """Select a deterministic stratified slice across (length, difficulty) buckets."""
    eligible = [r for r in rows if max_chars <= 0 or len(r.get("context", "")) <= max_chars]
    if limit <= 0 or limit >= len(eligible):
        return eligible
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in eligible:
        buckets[(str(r.get("length", "?")), str(r.get("difficulty", "?")))].append(r)
    keys = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for k in keys:
            if idx < len(buckets[k]) and len(selected) < limit:
                selected.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def fetch_hle_diamond() -> list[dict[str, Any]]:
    """Fetch and cache text-only rows from gated HF `cais/hle-diamond` via uvx."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / "hle_diamond_text.json"
    if not cache_path.exists():
        print(f"[download] extracting text-only cais/hle-diamond -> {cache_path} ...", flush=True)
        script = (
            "import json, sys, pyarrow.parquet as pq\n"
            "from huggingface_hub import hf_hub_download\n"
            "p = hf_hub_download('cais/hle-diamond', 'data/test-00000-of-00001.parquet', repo_type='dataset')\n"
            "rows = [r for r in pq.read_table(p).to_pylist() if not r.get('image')]\n"
            "out = [{k: r.get(k) for k in ('id','question','answer','answer_type','category','raw_subject','partition')} for r in rows]\n"
            "open(sys.argv[1], 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))\n"
            "print(f'cached {len(out)} text-only HLE-Diamond rows')\n"
        )
        tmp = cache_path.with_suffix(".tmp")
        subprocess.run(
            ["uvx", "--with", "pyarrow", "--with", "huggingface_hub", "python3", "-c", script, str(tmp)],
            check=True,
        )
        tmp.rename(cache_path)
    return json.loads(cache_path.read_text(encoding="utf-8"))


def stratified_hle(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deterministic stratified slice across (category, answer_type)."""
    if limit <= 0 or limit >= len(rows):
        return rows
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        buckets[(str(r.get("category", "?")), str(r.get("answer_type", "?")))].append(r)
    keys = sorted(buckets.keys())
    selected: list[dict[str, Any]] = []
    idx = 0
    while len(selected) < limit:
        added = False
        for k in keys:
            if idx < len(buckets[k]) and len(selected) < limit:
                selected.append(buckets[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return selected


def fetch_mrcr_v2_8needle(*, min_tokens: int = 262144, max_tokens: int = 524288) -> list[dict[str, Any]]:
    """Fetch and cache OpenAI MRCR v2 8-needle tasks in the 256K-512K token bin."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = CACHE_DIR / f"mrcr_v2_8needle_{min_tokens}_{max_tokens}.json"
    if not cache_path.exists():
        print(f"[download] extracting openai/mrcr 8needle ({min_tokens}..{max_tokens} tok) -> {cache_path} ...", flush=True)
        script = (
            "import json, sys, pyarrow.parquet as pq, tiktoken\n"
            "from huggingface_hub import hf_hub_download\n"
            "min_t, max_t, out_p = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]\n"
            "enc = tiktoken.get_encoding('o200k_base')\n"
            "out = []\n"
            "for fn in ('8needle/8needle_0.parquet', '8needle/8needle_1.parquet'):\n"
            "    p = hf_hub_download('openai/mrcr', fn, repo_type='dataset')\n"
            "    for idx, r in enumerate(pq.read_table(p).to_pylist()):\n"
            "        nc = int(r.get('n_chars') or 0)\n"
            "        if nc < min_t * 2 or nc > max_t * 6:\n"
            "            continue\n"
            "        msgs = json.loads(r['prompt'])\n"
            "        ntok = sum(len(enc.encode(m['content'])) for m in msgs) + len(enc.encode(r['answer']))\n"
            "        if min_t < ntok <= max_t:\n"
            "            out.append({\n"
            "                'id': f\"{fn.split('/')[-1].removesuffix('.parquet')}_{idx:04d}\",\n"
            "                'messages': msgs,\n"
            "                'answer': r['answer'],\n"
            "                'random_string_to_prepend': r['random_string_to_prepend'],\n"
            "                'o200k_tokens': ntok,\n"
            "                'n_chars': nc,\n"
            "                'desired_msg_index': int(r.get('desired_msg_index') or 0),\n"
            "                'total_messages': int(r.get('total_messages') or 0),\n"
            "            })\n"
            "out.sort(key=lambda x: x['o200k_tokens'])\n"
            "open(out_p, 'w', encoding='utf-8').write(json.dumps(out, ensure_ascii=False))\n"
            "print(f'cached {len(out)} MRCR v2 8-needle rows in ({min_t}, {max_t}]')\n"
        )
        tmp = cache_path.with_suffix(".tmp")
        subprocess.run(
            ["uvx", "--with", "pyarrow", "--with", "huggingface_hub", "--with", "tiktoken", "python3", "-c", script, str(min_tokens), str(max_tokens), str(tmp)],
            check=True,
        )
        tmp.rename(cache_path)
    return json.loads(cache_path.read_text(encoding="utf-8"))


def grade_mrcr(response_text: str, answer: str, prefix: str) -> tuple[bool, str, float]:
    """OpenAI official MRCR SequenceMatcher grader."""
    resp = response_text.strip()
    if not resp.startswith(prefix):
        return False, resp[:60], 0.0
    r_body = resp.removeprefix(prefix)
    a_body = answer.removeprefix(prefix)
    ratio = float(SequenceMatcher(None, r_body, a_body).ratio())
    return ratio >= 0.9, f"ratio={ratio:.3f}", ratio


def grade_hle(response_text: str, expected: str, answer_type: str) -> tuple[bool, str]:
    """Deterministic grader for HLE-Diamond (multipleChoice or exactMatch)."""
    if answer_type == "multipleChoice":
        exp = expected.strip().upper()
        patterns = [
            r"(?:correct answer|final answer|answer)\s*(?:is|:)\s*\(?([A-Z])\)?",
            r"\\boxed\{\s*\(?([A-Z])\)?\s*\}",
            r"^\s*\(?([A-Z])\)?(?:\s*[\.\)]|$)",
        ]
        for pat in patterns:
            matches = re.findall(pat, response_text, re.I | re.M)
            if matches:
                got = matches[-1].upper()
                return got == exp, got
        tail = re.findall(r"\b([A-Z])\b", response_text[-160:])
        got = tail[-1].upper() if tail else ""
        return got == exp, got
    # exactMatch: try math/boxed equivalence first, then case-insensitive normalized string match
    ok, got = grade_math(response_text, expected, integer_only=False)
    if ok:
        return True, got
    extracted = extract_boxed(response_text)
    if extracted is None:
        m = re.search(r"(?:final answer|exact answer|answer)\s*(?:is|:)\s*([^\n]+)", response_text, re.I)
        extracted = m.group(1).strip() if m else response_text.strip().splitlines()[-1].strip() if response_text.strip() else ""
    norm_g = re.sub(r"[\s\.,;:'\"`]+", " ", extracted.strip().lower()).strip()
    norm_e = re.sub(r"[\s\.,;:'\"`]+", " ", expected.strip().lower()).strip()
    return (norm_g != "" and norm_g == norm_e), extracted[:120]


# ---------------------------------------------------------------------------
# Answer extraction & grading
# ---------------------------------------------------------------------------

def extract_boxed(text: str) -> str | None:
    """Return the last \\boxed{...} expression handling balanced braces."""
    matches = []
    i = 0
    marker = "\\boxed{"
    while True:
        pos = text.find(marker, i)
        if pos == -1:
            break
        depth = 1
        j = pos + len(marker)
        while j < len(text) and depth > 0:
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
            j += 1
        if depth == 0:
            matches.append(text[pos + len(marker) : j - 1].strip())
        i = j
    return matches[-1] if matches else None


def normalize_math_answer(ans: str | None) -> str:
    if ans is None:
        return ""
    s = str(ans).strip()
    s = s.replace("\\$", "").replace("$", "").replace(",", "").replace(" ", "")
    s = s.replace("\\displaystyle", "").replace("\\left", "").replace("\\right", "")
    if "=" in s:
        s = s.rsplit("=", 1)[-1]
    s = re.sub(r"^\\text\{(.+)\}$", r"\1", s)
    s = re.sub(r"^\\mathrm\{(.+)\}$", r"\1", s)
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", s)
    s = re.sub(r"\\(?:d|t)?frac(\d)(\d)", r"\1/\2", s)
    s = s.rstrip(".")
    # Canonicalize pure integers (e.g., "070" -> "70")
    if re.fullmatch(r"-?\d+", s):
        return str(int(s))
    return s


def _try_eval_math_expr(expr: str) -> float | None:
    """Safely evaluate simple closed-form LaTeX/arithmetic expressions (pi, sqrt, +, -, *, /, ^)."""
    import math as _math

    s = expr.strip()
    if not s:
        return None
    s = re.sub(r"\\(?:d|t)?frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
    s = re.sub(r"\\sqrt\s*(\d+)", r"sqrt(\1)", s)
    s = s.replace("\\pi", "pi").replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
    s = s.replace("{", "(").replace("}", ")")
    # Insert implicit multiplication: 2pi -> 2*pi, 2sqrt -> 2*sqrt, 2( -> 2*(, )pi -> )*pi
    s = re.sub(r"(\d)(pi|sqrt|\()", r"\1*\2", s)
    s = re.sub(r"(\)|pi)(\d|pi|sqrt|\()", r"\1*\2", s)
    if not re.fullmatch(r"[0-9a-zA-Z_+\-*/().\s]+", s):
        return None
    try:
        val = eval(s, {"__builtins__": {}}, {"pi": _math.pi, "sqrt": _math.sqrt, "e": _math.e})
        return float(val) if isinstance(val, (int, float)) and _math.isfinite(val) else None
    except Exception:
        return None


def grade_math(response_text: str, expected: Any, *, integer_only: bool = False) -> tuple[bool, str]:
    extracted = extract_boxed(response_text)
    if extracted is None:
        # Fallback: look for "Final Answer: X" or last standalone number/token on final line
        m = re.search(r"(?:final answer|answer)\s*(?:is|:)\s*([^\n.;]+)", response_text, re.I)
        if m:
            extracted = m.group(1).strip()
        elif integer_only:
            nums = re.findall(r"\b\d{1,4}\b", response_text[-300:])
            extracted = nums[-1] if nums else ""
    norm_got = normalize_math_answer(extracted)
    norm_exp = normalize_math_answer(str(expected))
    if integer_only and re.fullmatch(r"\d+", norm_got) and re.fullmatch(r"\d+", norm_exp):
        return int(norm_got) == int(norm_exp), norm_got
    if norm_got != "" and norm_got == norm_exp:
        return True, norm_got
    if not integer_only and norm_got:
        vg, ve = _try_eval_math_expr(norm_got), _try_eval_math_expr(norm_exp)
        if vg is not None and ve is not None and abs(vg - ve) <= 1e-9 * max(1.0, abs(ve)):
            return True, norm_got
    return False, norm_got


def grade_mcq(response_text: str, expected: str) -> tuple[bool, str]:
    exp = expected.strip().upper()
    # Prefer explicit patterns first
    patterns = [
        r"(?:correct answer|final answer|answer)\s*(?:is|:)\s*\(?([A-D])\)?",
        r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
        r"^\s*\(?([A-D])\)?(?:\s*[\.\)]|$)",
    ]
    for pat in patterns:
        matches = re.findall(pat, response_text, re.I | re.M)
        if matches:
            got = matches[-1].upper()
            return got == exp, got
    tail = re.findall(r"\b([A-D])\b", response_text[-160:])
    got = tail[-1].upper() if tail else ""
    return got == exp, got


# ---------------------------------------------------------------------------
# inkspren serve HTTP client
# ---------------------------------------------------------------------------

def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_for_server(port: int, proc: subprocess.Popen[str], timeout_s: float = 180.0) -> float:
    t0 = time.monotonic()
    url = f"http://127.0.0.1:{port}/v1/messages"
    while time.monotonic() - t0 < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"inkspren serve exited early (rc={proc.returncode})")
        try:
            req = urllib.request.Request(url, data=b"{}", headers={"content-type": "application/json"}, method="POST")
            urllib.request.urlopen(req, timeout=2.0)
            return time.monotonic() - t0
        except urllib.error.HTTPError:
            return time.monotonic() - t0
        except Exception:
            time.sleep(0.25)
    raise TimeoutError(f"inkspren serve did not become ready within {timeout_s}s")


def _detect_verbatim_loop(tail: str) -> str | None:
    """Detect degenerate consecutive verbatim loops (periods 1..1500 chars) in streamed output."""
    n = len(tail)
    if n < 160:
        return None
    # Short token loops (1..24 chars): repeated >= 16 times and >= 160 chars
    for p in range(1, 25):
        need = max(160, p * 16)
        if n < need:
            continue
        unit = tail[-p:]
        if not unit.strip():
            continue
        seg = tail[-need:]
        reps = (need + p - 1) // p
        if seg == (unit * reps)[-need:]:
            return unit
    # Medium phrase/sentence loops (25..240 chars): repeated >= 6 consecutive times
    for p in range(25, 241):
        need = p * 6
        if n < need:
            break
        if tail[-1] != tail[-1 - p]:
            continue
        unit = tail[-p:]
        if not unit.strip():
            continue
        if tail[-need:] == unit * 6:
            return unit
    # Long multi-sentence/list cycles (241..1500 chars): repeated >= 4 consecutive times
    for p in range(241, 1501):
        need = p * 4
        if n < need:
            break
        if tail[-1] != tail[-1 - p] or tail[-8] != tail[-8 - p]:
            continue
        unit = tail[-p:]
        if not unit.strip():
            continue
        if tail[-need:] == unit * 4:
            return unit
    return None


def post_message(
    port: int,
    *,
    prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    max_tokens: int,
    temperature: float,
    timeout_s: float | None = None,
) -> dict[str, Any]:
    msg_list = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
    body = json.dumps(
        {
            "model": "inkling-2-mini",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
            "messages": msg_list,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/messages",
        data=body,
        headers={"content-type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    urlopen_kwargs = {"timeout": timeout_s} if timeout_s is not None else {}
    text_parts: list[str] = []
    think_parts: list[str] = []
    tail_buf = ""
    chars_since_check = 0
    in_tok = 0
    out_tok = 0
    delta_count = 0
    stop_reason: str | None = None
    loop_unit: str | None = None

    with urllib.request.urlopen(req, **urlopen_kwargs) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            ev = json.loads(payload_str)
            ev_type = ev.get("type", "")
            if ev_type == "message_start":
                usage = (ev.get("message") or {}).get("usage") or {}
                in_tok = int(usage.get("input_tokens", in_tok))
            elif ev_type == "content_block_delta":
                delta = ev.get("delta") or {}
                piece = ""
                if delta.get("type") == "text_delta" and delta.get("text"):
                    piece = delta["text"]
                    text_parts.append(piece)
                elif delta.get("type") == "thinking_delta" and delta.get("thinking"):
                    piece = delta["thinking"]
                    think_parts.append(piece)
                if piece:
                    delta_count += 1
                    tail_buf = (tail_buf + piece)[-8000:]
                    chars_since_check += len(piece)
                    if chars_since_check >= 96:
                        chars_since_check = 0
                        hit = _detect_verbatim_loop(tail_buf)
                        if hit is not None:
                            loop_unit = hit
                            stop_reason = "loop_abort"
                            break
            elif ev_type == "message_delta":
                usage = ev.get("usage") or {}
                if usage.get("output_tokens"):
                    out_tok = int(usage["output_tokens"])
                d = ev.get("delta") or {}
                if d.get("stop_reason"):
                    stop_reason = d["stop_reason"]
            elif ev_type == "message_stop":
                break
            elif ev_type == "error":
                raise RuntimeError(f"serve stream error: {ev.get('error')}")

    wall_s = time.monotonic() - t0
    text = "".join(text_parts)
    thinking = "".join(think_parts)
    if out_tok == 0 and delta_count > 0:
        out_tok = delta_count
    return {
        "wall_s": round(wall_s, 3),
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "http_tok_s": round(out_tok / wall_s, 2) if wall_s > 0 and out_tok > 0 else 0.0,
        "text": text,
        "thinking_chars": len(thinking),
        "stop_reason": stop_reason,
        "loop_unit": loop_unit,
    }


def load_albedo_daemon() -> tuple[str, str]:
    daemon_path = Path.home() / ".albedo" / "daemon.json"
    if not daemon_path.exists():
        raise FileNotFoundError(f"albedo daemon record not found at {daemon_path}")
    info = json.loads(daemon_path.read_text(encoding="utf-8"))
    host = info.get("host", "127.0.0.1")
    port = info["port"]
    base = (info.get("endpoint") or info.get("url") or f"http://{host}:{port}").rstrip("/")
    token = info.get("token") or info.get("auth_token") or info.get("bearer_token")
    if not token:
        raise RuntimeError(f"no bearer token in {daemon_path}")
    return base, str(token)


def post_albedo_chat(
    base_url: str,
    token: str,
    *,
    model_id: str,
    prompt: str | None = None,
    messages: list[dict[str, Any]] | None = None,
    effort: str | None = None,
    timeout_s: float | None = 600.0,
    max_retries: int = 2,
) -> dict[str, Any]:
    msg_list = messages if messages is not None else [{"role": "user", "content": prompt or ""}]
    payload: dict[str, Any] = {
        "model": model_id,
        "messages": msg_list,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if effort:
        payload["reasoning_effort"] = effort
    raw_body = json.dumps(payload).encode("utf-8")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    url = f"{base_url}/extensions/proxy/v1/chat/completions"
    urlopen_kwargs = {"timeout": timeout_s} if timeout_s is not None else {}

    t0 = time.monotonic()
    for attempt in range(max_retries + 1):
        t0 = time.monotonic()
        req = urllib.request.Request(url, data=raw_body, headers=headers, method="POST")
        try:
            text_parts: list[str] = []
            think_parts: list[str] = []
            usage: dict[str, Any] = {}
            finish_reason: str | None = None
            with urllib.request.urlopen(req, **urlopen_kwargs) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if "error" in chunk and chunk["error"]:
                        raise RuntimeError(f"stream error: {chunk['error']}")
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        if delta.get("content"):
                            text_parts.append(delta["content"])
                        if delta.get("reasoning_content"):
                            think_parts.append(delta["reasoning_content"])
            wall_s = time.monotonic() - t0
            text = "".join(text_parts)
            thinking = "".join(think_parts)
            in_tok = int(usage.get("prompt_tokens", 0))
            out_tok = int(usage.get("completion_tokens", 0))
            reasoning_tok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))
            return {
                "wall_s": round(wall_s, 3),
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "reasoning_tokens": reasoning_tok,
                "http_tok_s": round(out_tok / wall_s, 2) if wall_s > 0 and out_tok > 0 else 0.0,
                "text": text,
                "thinking_chars": len(thinking),
                "stop_reason": finish_reason,
            }
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                delay = min(30.0, 2.0 * (2 ** attempt))
                print(f"  [retry] HTTP {exc.code} on {model_id} (attempt {attempt + 1}/{max_retries + 1}), sleeping {delay:.0f}s ...", flush=True)
                time.sleep(delay)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, RuntimeError) as exc:
            elapsed = time.monotonic() - t0
            # Never retry long-running (>=300s) stream cutoffs (e.g. 900s proxy/upstream ceiling).
            if attempt < max_retries and elapsed < 300.0:
                delay = min(30.0, 2.0 * (2 ** attempt))
                print(
                    f"  [retry] {type(exc).__name__} ({exc}) after {elapsed:.1f}s on {model_id} "
                    f"(attempt {attempt + 1}/{max_retries + 1}), sleeping {delay:.0f}s ...",
                    flush=True,
                )
                time.sleep(delay)
                continue
            raise
    raise RuntimeError("unreachable")


def load_completed_tasks(out_path: Path, *, retry_truncated: bool = False) -> set[str]:
    done: set[str] = set()
    if not out_path.exists():
        return done
    kept: list[str] = []
    with out_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            try:
                rec = json.loads(raw)
                is_trunc = rec.get("metrics", {}).get("stop_reason") == "max_tokens"
                if retry_truncated and is_trunc:
                    continue
                kept.append(raw)
                if rec.get("status") == "ok":
                    done.add(str(rec["task"]))
            except Exception:
                kept.append(raw)
    if retry_truncated:
        out_path.write_text(("\n".join(kept) + "\n") if kept else "", encoding="utf-8")
    return done


# ---------------------------------------------------------------------------
# Suite executors
# ---------------------------------------------------------------------------

def build_suite_tasks(suite: str, limit: int, longbench_max_chars: int) -> list[dict[str, Any]]:
    if suite == "apex_2025":
        rows = fetch_hf_rows("MathArena/apex_2025")
        tasks = [
            {
                "id": f"apex2025_{r['problem_idx']:02d}",
                "prompt": (
                    "Solve the following olympiad mathematics problem carefully. "
                    "Put your final answer inside \\boxed{...}.\n\n"
                    f"{r['problem']}"
                ),
                "expected": str(r["answer"]),
                "meta": {"source": r.get("source", "")},
                "kind": "math",
                "integer_only": False,
                "max_tokens": 10_000_000,
                "temp": 1.0,
                "timeout_s": None,
            }
            for r in rows
        ]
        return tasks[:limit] if limit > 0 else tasks

    if suite in ("aime_2025", "aime_2026"):
        ds = f"MathArena/{suite}"
        rows = fetch_hf_rows(ds)
        tasks = [
            {
                "id": f"{suite}_{r['problem_idx']:02d}",
                "prompt": (
                    "Solve the following AIME mathematics problem. The final answer is an integer from 0 to 999. "
                    "Put your final integer answer inside \\boxed{...}.\n\n"
                    f"{r['problem']}"
                ),
                "expected": str(r["answer"]),
                "meta": {"problem_type": r.get("problem_type", [])},
                "kind": "math",
                "integer_only": True,
                "max_tokens": 10_000_000,
                "temp": 1.0,
                "timeout_s": None,
            }
            for r in rows
        ]
        return tasks[:limit] if limit > 0 else tasks

    if suite == "longbench_v2":
        rows = stratified_longbench(fetch_longbench_v2(), limit=limit, max_chars=longbench_max_chars)
        tasks = [
            {
                "id": f"lbv2_{r['_id']}",
                "prompt": (
                    "Read the following document carefully and answer the multiple-choice question below.\n\n"
                    f"{r['context']}\n\n"
                    f"Question: {r['question']}\n"
                    f"(A) {r['choice_A']}\n"
                    f"(B) {r['choice_B']}\n"
                    f"(C) {r['choice_C']}\n"
                    f"(D) {r['choice_D']}\n\n"
                    "End your response with exactly: The correct answer is (X)"
                ),
                "expected": str(r["answer"]).strip().upper(),
                "meta": {
                    "domain": r.get("domain", ""),
                    "sub_domain": r.get("sub_domain", ""),
                    "difficulty": r.get("difficulty", ""),
                    "length": r.get("length", ""),
                    "context_chars": len(r.get("context", "")),
                },
                "kind": "mcq",
                "integer_only": False,
                "max_tokens": 10_000_000,
                "temp": 1.0,
                "timeout_s": None,
            }
            for r in rows
        ]
        return tasks

    if suite == "hle_diamond":
        rows = stratified_hle(fetch_hle_diamond(), limit=limit)
        tasks = []
        for r in rows:
            atype = str(r.get("answer_type", "exactMatch"))
            if atype == "multipleChoice":
                instr = "Answer the following expert multiple-choice question. End with: The correct answer is (X)"
            else:
                instr = "Answer the following expert question accurately and concisely. Put your exact final answer inside \\boxed{...}."
            tasks.append(
                {
                    "id": f"hle_{r['id']}",
                    "prompt": f"{instr}\n\n{r['question']}",
                    "expected": str(r["answer"]),
                    "meta": {
                        "category": r.get("category", ""),
                        "raw_subject": r.get("raw_subject", ""),
                        "answer_type": atype,
                        "partition": r.get("partition", ""),
                    },
                    "kind": "hle",
                    "answer_type": atype,
                    "integer_only": False,
                    "max_tokens": 10_000_000,
                    "temp": 1.0,
                    "timeout_s": None,
                }
            )
        return tasks

    if suite == "mrcr_v2":
        rows = fetch_mrcr_v2_8needle()
        if limit > 0 and limit < len(rows):
            # Uniformly spaced across the sorted 256K-512K token spectrum
            step = len(rows) / limit
            rows = [rows[int(i * step)] for i in range(limit)]
        tasks = []
        for r in rows:
            msgs = r["messages"]
            tasks.append(
                {
                    "id": f"mrcr8_{r['id']}",
                    "prompt": "",
                    "messages": msgs,
                    "expected": str(r["answer"]),
                    "prefix": str(r["random_string_to_prepend"]),
                    "meta": {
                        "n_needles": 8,
                        "o200k_tokens": r.get("o200k_tokens", 0),
                        "n_chars": r.get("n_chars", 0),
                        "total_messages": r.get("total_messages", len(msgs)),
                    },
                    "kind": "mrcr",
                    "integer_only": False,
                    "max_tokens": 131_072,
                    "temp": 1.0,
                    "timeout_s": None,
                }
            )
        return tasks

    raise ValueError(f"Unknown suite: {suite}")


def run_arm_suites(
    bin_path: Path,
    model: str,
    arm_name: str,
    suites: list[str],
    *,
    effort: str,
    limit: int,
    longbench_max_chars: int,
    rebuild_report: bool,
    retry_truncated: bool = False,
    log_tokens: bool = False,
    loop_break: int = 2,
    llm_judge_model: str = "",
    llm_judge_effort: str = "low",
    cartridge_dirs: list[str] | None = None,
    cartridge_warm_tail: int = 0,
) -> None:
    arm = ARMS[arm_name]
    port = find_free_port()
    cart_flags: list[str] = []
    for d in (cartridge_dirs or []):
        cart_flags.extend(["--cartridge-dir", d])
    if cartridge_warm_tail > 0:
        cart_flags.extend(["--cartridge-warm-tail", str(cartridge_warm_tail)])
    cmd = [
        str(bin_path),
        "serve",
        "--model",
        model,
        "--port",
        str(port),
        "--effort",
        effort,
        "--seed",
        "42",
        "--loop-break",
        str(loop_break),
        *(["--serve-log-tokens"] if log_tokens else []),
        *cart_flags,
        *arm["flags"],
    ]
    print(f"[eval] starting inkspren serve arm={arm_name} on :{port} ...", flush=True)
    stderr_log = None
    stderr_path = None
    if log_tokens:
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=None, text=True)
    else:
        stderr_log = tempfile.NamedTemporaryFile(mode="w+", prefix=f"inkspren-eval-{arm_name}-", suffix=".log", delete=False)
        stderr_path = Path(stderr_log.name)
        proc = subprocess.Popen(cmd, cwd=REPO_ROOT, stdout=subprocess.DEVNULL, stderr=stderr_log, text=True)
    try:
        load_s = wait_for_server(port, proc)
        print(f"[eval] arm={arm_name} ready in {load_s:.2f}s", flush=True)
        _ = post_message(port, prompt="Reply OK.", max_tokens=16, temperature=0.0, timeout_s=60.0)

        eff_suffix = "" if effort == "medium" else f"_{effort}"
        for suite in suites:
            out_path = RESULTS_DIR / f"eval_{suite}_{arm_name}{eff_suffix}.jsonl"
            done = load_completed_tasks(out_path, retry_truncated=retry_truncated)
            tasks = build_suite_tasks(suite, limit=limit, longbench_max_chars=longbench_max_chars)
            pending = [t for t in tasks if t["id"] not in done]
            print(
                f"\n[suite] {suite} arm={arm_name}: total={len(tasks)} already_done={len(done)} pending={len(pending)}",
                flush=True,
            )
            passed_so_far = 0
            ran_so_far = 0
            for idx, task in enumerate(pending, 1):
                p_chars = sum(len(m.get("content", "")) for m in task["messages"]) if task.get("messages") else len(task["prompt"])
                print(
                    f"\n  [{idx}/{len(pending)}] {suite}/{task['id']} (prompt_chars={p_chars:,}) ...",
                    flush=True,
                )
                try:
                    res = post_message(
                        port,
                        prompt=task["prompt"] if not task.get("messages") else None,
                        messages=task.get("messages"),
                        max_tokens=task["max_tokens"],
                        temperature=task["temp"],
                        timeout_s=task["timeout_s"],
                    )
                    status, notes = "ok", (f"loop_abort: {res['loop_unit']!r}" if res.get("loop_unit") else "")
                except Exception as exc:
                    res = {"wall_s": 0.0, "input_tokens": 0, "output_tokens": 0, "http_tok_s": 0.0, "text": "", "stop_reason": "error"}
                    status, notes = "error", str(exc)[:300]

                score_val: float | None = None
                judge_meta: dict[str, Any] = {}
                if status == "ok":
                    if task["kind"] == "math":
                        passed, extracted = grade_math(res["text"], task["expected"], integer_only=task["integer_only"])
                    elif task["kind"] == "hle":
                        passed, extracted = grade_hle(res["text"], task["expected"], task.get("answer_type", "exactMatch"))
                        if llm_judge_model:
                            sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "harness"))
                            from llm_judge import judge_answer

                            jres = judge_answer(
                                suite=suite,
                                task_id=task["id"],
                                question=task["prompt"],
                                expected=task["expected"],
                                output_text=res["text"],
                                judge_model=llm_judge_model,
                                judge_effort=llm_judge_effort,
                            )
                            judge_meta["heuristic_passed"] = passed
                            judge_meta.update(jres)
                            if not jres.get("judge_error"):
                                passed = bool(jres["judge_passed"])
                                if jres.get("judge_extracted"):
                                    extracted = str(jres["judge_extracted"])[:120]
                    elif task["kind"] == "mrcr":
                        passed, extracted, score_val = grade_mrcr(res["text"], task["expected"], task["prefix"])
                    else:
                        passed, extracted = grade_mcq(res["text"], task["expected"])
                else:
                    passed, extracted = False, ""

                ran_so_far += 1
                if passed:
                    passed_so_far += 1

                metrics_dict: dict[str, Any] = {
                    "passed": passed,
                    "expected": task["expected"][:240],
                    "extracted": extracted,
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "thinking_chars": res.get("thinking_chars", 0),
                    "wall_s": res["wall_s"],
                    "http_tok_s": res["http_tok_s"],
                    "stop_reason": res["stop_reason"],
                    "response_tail": res["text"][-400:],
                    **judge_meta,
                }
                if score_val is not None:
                    metrics_dict["score"] = round(score_val, 4)

                rec = make_record(
                    suite=f"eval_{suite}",
                    task=task["id"],
                    model=f"inkling-2-mini-{model}",
                    config={
                        "arm": arm_name,
                        "label": arm["label"],
                        "kv_mode": arm["kv_mode"],
                        "effort": effort,
                        "temp": task["temp"],
                        "max_tokens": task["max_tokens"],
                        **task["meta"],
                    },
                    metrics=metrics_dict,
                    status=status,
                    notes=notes,
                )
                append_jsonl(out_path, rec)
                # Save resumable native Anthropic transcript for interactive post-mortem via resume_session.py.
                try:
                    traj_dir = CACHE_DIR / "trajectories" / f"{suite}_{arm_name}_{effort}"
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    safe_tid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(task["id"]))
                    asst_blocks: list[dict[str, Any]] = []
                    if res.get("thinking"):
                        asst_blocks.append({"type": "thinking", "thinking": str(res["thinking"])})
                    asst_blocks.append({"type": "text", "text": str(res.get("text") or "")})
                    (traj_dir / f"{safe_tid}.json").write_text(
                        json.dumps(
                            {
                                "system": task.get("system") or None,
                                "tools": [],
                                "messages": [
                                    {"role": "user", "content": task["prompt"]},
                                    {"role": "assistant", "content": asst_blocks},
                                ],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                print(
                    f"\n     -> {'PASS' if passed else 'FAIL'} (got={extracted!r} exp={task['expected']!r}) "
                    f"in={res['input_tokens']} out={res['output_tokens']} wall={res['wall_s']:.1f}s "
                    f"[{passed_so_far}/{ran_so_far}]",
                    flush=True,
                )

            if rebuild_report:
                subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                proc.kill()
        if stderr_log is not None:
            stderr_log.close()
        if stderr_path is not None:
            stderr_path.unlink(missing_ok=True)
        time.sleep(0.5)


def run_albedo_suites(
    model_id: str,
    arm_name: str,
    suites: list[str],
    *,
    effort: str,
    limit: int,
    longbench_max_chars: int,
    concurrency: int,
    rebuild_report: bool,
    retry_truncated: bool = False,
    llm_judge_model: str = "",
    llm_judge_effort: str = "low",
) -> None:
    base_url, token = load_albedo_daemon()
    print(f"[eval] using albedo proxy at {base_url} model={model_id} effort={effort} concurrency={concurrency}", flush=True)

    for suite in suites:
        out_path = RESULTS_DIR / f"eval_{suite}_{arm_name}.jsonl"
        done = load_completed_tasks(out_path, retry_truncated=retry_truncated)
        tasks = build_suite_tasks(suite, limit=limit, longbench_max_chars=longbench_max_chars)
        pending = [t for t in tasks if t["id"] not in done]
        print(
            f"\n[suite] {suite} arm={arm_name} (albedo {model_id}): total={len(tasks)} already_done={len(done)} pending={len(pending)}",
            flush=True,
        )
        passed_so_far = 0
        ran_so_far = 0

        def _run_one(task: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], str, str]:
            try:
                res = post_albedo_chat(
                    base_url,
                    token,
                    model_id=model_id,
                    prompt=task["prompt"] if not task.get("messages") else None,
                    messages=task.get("messages"),
                    effort=effort,
                    timeout_s=600.0,
                )
                return task, res, "ok", ""
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:300]
                except Exception:
                    pass
                res = {"wall_s": 0.0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "http_tok_s": 0.0, "text": "", "stop_reason": "error"}
                return task, res, "error", f"HTTP {exc.code}: {err_body}"
            except Exception as exc:
                res = {"wall_s": 0.0, "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": 0, "http_tok_s": 0.0, "text": "", "stop_reason": "error"}
                return task, res, "error", str(exc)[:300]

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futs = [pool.submit(_run_one, task) for task in pending]
            for fut in as_completed(futs):
                task, res, status, notes = fut.result()
                score_val: float | None = None
                judge_meta: dict[str, Any] = {}
                if status == "ok":
                    if task["kind"] == "math":
                        passed, extracted = grade_math(res["text"], task["expected"], integer_only=task["integer_only"])
                    elif task["kind"] == "hle":
                        passed, extracted = grade_hle(res["text"], task["expected"], task.get("answer_type", "exactMatch"))
                        if llm_judge_model:
                            sys.path.insert(0, str(REPO_ROOT / "benchmarks" / "harness"))
                            from llm_judge import judge_answer

                            jres = judge_answer(
                                suite=suite,
                                task_id=task["id"],
                                question=task["prompt"],
                                expected=task["expected"],
                                output_text=res["text"],
                                judge_model=llm_judge_model,
                                judge_effort=llm_judge_effort,
                            )
                            judge_meta["heuristic_passed"] = passed
                            judge_meta.update(jres)
                            if not jres.get("judge_error"):
                                passed = bool(jres["judge_passed"])
                                if jres.get("judge_extracted"):
                                    extracted = str(jres["judge_extracted"])[:120]
                    elif task["kind"] == "mrcr":
                        passed, extracted, score_val = grade_mrcr(res["text"], task["expected"], task["prefix"])
                    else:
                        passed, extracted = grade_mcq(res["text"], task["expected"])
                else:
                    passed, extracted = False, ""

                ran_so_far += 1
                if passed:
                    passed_so_far += 1

                metrics_dict: dict[str, Any] = {
                    "passed": passed,
                    "expected": task["expected"][:240],
                    "extracted": extracted,
                    "input_tokens": res["input_tokens"],
                    "output_tokens": res["output_tokens"],
                    "reasoning_tokens": res.get("reasoning_tokens", 0),
                    "thinking_chars": res.get("thinking_chars", 0),
                    "wall_s": res["wall_s"],
                    "http_tok_s": res["http_tok_s"],
                    "stop_reason": res["stop_reason"],
                    "response_tail": res["text"][-400:],
                    **judge_meta,
                }
                if score_val is not None:
                    metrics_dict["score"] = round(score_val, 4)

                rec = make_record(
                    suite=f"eval_{suite}",
                    task=task["id"],
                    model=model_id,
                    config={
                        "arm": arm_name,
                        "label": f"{model_id} (albedo ref, effort={effort})",
                        "kv_mode": "remote_api",
                        "effort": effort,
                        **task["meta"],
                    },
                    metrics=metrics_dict,
                    status=status,
                    notes=notes,
                )
                append_jsonl(out_path, rec)
                # Save resumable native Anthropic transcript for interactive post-mortem via resume_session.py.
                try:
                    traj_dir = CACHE_DIR / "trajectories" / f"{suite}_{arm_name}_{effort}"
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    safe_tid = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(task["id"]))
                    asst_blocks: list[dict[str, Any]] = []
                    if res.get("thinking"):
                        asst_blocks.append({"type": "thinking", "thinking": str(res["thinking"])})
                    asst_blocks.append({"type": "text", "text": str(res.get("text") or "")})
                    (traj_dir / f"{safe_tid}.json").write_text(
                        json.dumps(
                            {
                                "system": task.get("system") or None,
                                "tools": [],
                                "messages": [
                                    {"role": "user", "content": task["prompt"]},
                                    {"role": "assistant", "content": asst_blocks},
                                ],
                            },
                            indent=2,
                        ),
                        encoding="utf-8",
                    )
                except Exception:
                    pass
                print(
                    f"  [{ran_so_far}/{len(pending)}] {suite}/{task['id']} -> {'PASS' if passed else 'FAIL'} "
                    f"(got={extracted!r} exp={task['expected']!r}) "
                    f"in={res['input_tokens']} out={res['output_tokens']} wall={res['wall_s']:.1f}s "
                    f"[{passed_so_far}/{ran_so_far}]" + (f" err={notes}" if notes else ""),
                    flush=True,
                )

        if rebuild_report:
            subprocess.run([sys.executable, str(REPO_ROOT / "benchmarks" / "report" / "build_report.py")], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bin", type=Path, default=REPO_ROOT / "target" / "release" / "inkspren")
    ap.add_argument("--model", default="iq3")
    ap.add_argument("--arms", nargs="+", default=["kv8_default"], choices=list(ARMS.keys()))
    ap.add_argument("--albedo-model", default=None, help="Run against local albedo proxy /extensions/proxy/v1/chat/completions with this model ID")
    ap.add_argument("--albedo-arm-name", default=None, help="Custom arm slug for --albedo-model output filename")
    ap.add_argument("--albedo-concurrency", type=int, default=4, help="Parallel worker threads for --albedo-model")
    ap.add_argument(
        "--suites",
        nargs="+",
        default=["apex_2025", "aime_2025", "aime_2026", "longbench_v2"],
        choices=["apex_2025", "aime_2025", "aime_2026", "longbench_v2", "hle_diamond", "mrcr_v2"],
    )
    ap.add_argument("--effort", default="medium", help="Reasoning effort passed to inkspren serve or albedo proxy (e.g. low, medium, 0.5, high)")
    ap.add_argument("--limit", type=int, default=0, help="Max tasks per suite (0 = all; stratified for longbench_v2)")
    ap.add_argument(
        "--longbench-max-chars",
        type=int,
        default=1100000,
        help="Cap raw context chars for LongBench-v2 (~250K tok default so short/medium/long buckets all fit cleanly)",
    )
    ap.add_argument("--rebuild-report", action="store_true")
    ap.add_argument("--retry-truncated", action="store_true", help="Drop prior stop_reason=max_tokens rows and re-run them")
    ap.add_argument("--log-tokens", action="store_true", help="Pass --serve-log-tokens and mirror serve stderr live")
    ap.add_argument("--loop-break", type=int, default=2, choices=(0, 1, 2, 3), help="Closed-loop loop-break strength passed to inkspren serve (default 2)")
    ap.add_argument("--llm-judge-model", default="", help="Optional local albedo proxy model (e.g. codex/gpt-6.2-sol) for HLE-Diamond grading + audit log")
    ap.add_argument("--llm-judge-effort", default="low", help="Reasoning effort for --llm-judge-model (default: low)")
    ap.add_argument("--cartridge-dir", action="append", default=[], help="Pre-indexed .ikv cartridge directory or file for serve splicing (repeatable)")
    ap.add_argument("--cartridge-warm-tail", type=int, default=0, help="Trailing tokens of each spliced span to prefill normally for SWA/conv warmup")
    args = ap.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.albedo_model:
        arm_slug = args.albedo_arm_name or re.sub(r"[^a-zA-Z0-9._-]+", "_", args.albedo_model).strip("_")
        run_albedo_suites(
            args.albedo_model,
            arm_slug,
            args.suites,
            effort=args.effort,
            limit=args.limit,
            longbench_max_chars=args.longbench_max_chars,
            concurrency=args.albedo_concurrency,
            rebuild_report=args.rebuild_report,
            retry_truncated=args.retry_truncated,
            llm_judge_model=args.llm_judge_model,
            llm_judge_effort=args.llm_judge_effort,
        )
        return 0

    if not args.bin.exists():
        sys.exit(f"binary not found: {args.bin}")

    for arm in args.arms:
        run_arm_suites(
            args.bin,
            args.model,
            arm,
            args.suites,
            effort=args.effort,
            limit=args.limit,
            longbench_max_chars=args.longbench_max_chars,
            rebuild_report=args.rebuild_report,
            retry_truncated=args.retry_truncated,
            log_tokens=args.log_tokens,
            loop_break=args.loop_break,
            llm_judge_model=args.llm_judge_model,
            llm_judge_effort=args.llm_judge_effort,
            cartridge_dirs=args.cartridge_dir,
            cartridge_warm_tail=args.cartridge_warm_tail,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

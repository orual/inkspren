#!/usr/bin/env python3
"""Free-running multistream rollout + Albedo LLM-as-a-judge evaluator.

Runs `inkspren multistream` autonomously (feeding only the episode's input channels
ch0..ch2 while letting the model generate ch3..ch6) on a stratified sample of the
frozen held-out eval suite, then grades each 7-channel transcript via the local
Albedo proxy (`benchmarks/harness/llm_judge.py`) and logs a full audit trail.

Usage:
  .venv-rocm/bin/python tools/multistream-lora/eval_albedo.py \
    --adapter data/multistream/runs/drift_test_stage2/best.imsa \
    --eval-jsonl data/multistream/eval/held_out_eval_v1_native/train.jsonl \
    --limit 8 --max-ticks 128 --device 1
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT / "tools" / "eval"))
from llm_judge import DEFAULT_JUDGE_MODEL, _extract_json_obj, load_albedo_daemon  # noqa: E402

DEFAULT_IQ3_GGUF = Path(
    "/home/orual/.cache/huggingface/hub/models--unsloth--Inkling-2-Mini-GGUF/"
    "snapshots/8078d149286eec7193795413b9e0643da6d11fa1/Inkling-2-Mini-UD-IQ3_XXS.gguf"
)
DEFAULT_INKSPREN_BIN = REPO_ROOT / "target" / "release" / "inkspren"
DEFAULT_TOKENIZE_BIN = REPO_ROOT / "target" / "release" / "examples" / "tokenize_batch"

SILENCE_ID = 200007
SPECIAL_NAMES = {
    200004: "<TXT>",
    200007: "·",
    200008: "<THK>",
    200010: "<EOM>",
    200011: "▫",
    200002: "<SYS>",
    200000: "<USR>",
    200001: "<EOS>",
}


def decode_tokens(ids: list[int], model_path: Path, tok_bin: Path) -> list[str]:
    """Decode token IDs using native inkspren tokenizer (fallback to raw IDs)."""
    if not ids:
        return []
    if not tok_bin.exists():
        return [SPECIAL_NAMES.get(i, f"[{i}]") for i in ids]
    req = json.dumps({"decode_ids": ids}) + "\n"
    p = subprocess.run(
        [str(tok_bin), str(model_path)],
        input=req,
        text=True,
        capture_output=True,
        check=False,
    )
    if p.returncode != 0 or not p.stdout.strip():
        return [SPECIAL_NAMES.get(i, f"[{i}]") for i in ids]
    out = json.loads(p.stdout.strip().splitlines()[0])
    pieces = out.get("pieces") or out.get("tokens") or []
    if len(pieces) != len(ids):
        return [SPECIAL_NAMES.get(i, f"[{i}]") for i in ids]
    return [SPECIAL_NAMES.get(tid, piece) for tid, piece in zip(ids, pieces)]


def run_free_rollout(
    *,
    inkspren_bin: Path,
    model_path: Path,
    adapter_path: Path | None,
    episode: dict[str, Any],
    max_ticks: int,
    device: int,
    greedy: bool = False,
    temp: float = 0.6,
    top_p: float = 0.95,
    seed: int = 42,
    silence_penalty: float = 0.0,
) -> list[dict[str, Any]]:
    ticks = episode["ticks"][:max_ticks]
    stdin_lines = [json.dumps({"inputs": t["inputs"]}) for t in ticks]
    cmd = [
        str(inkspren_bin),
        "multistream",
        "--model",
        str(model_path),
        "--max-ticks",
        str(len(ticks)),
    ]
    if greedy:
        cmd += ["--greedy"]
    else:
        cmd += ["--temp", str(temp), "--top-p", str(top_p), "--seed", str(seed)]
    if silence_penalty != 0.0:
        cmd += ["--silence-penalty", str(silence_penalty)]
    if adapter_path is not None:
        cmd += ["--adapter", str(adapter_path)]
    else:
        cmd += ["--base"]
        if ticks and len(ticks[0].get("inputs", [])) == 4:
            cmd += ["--layout", str(REPO_ROOT / "tools" / "multistream-data" / "layout_8ch.json")]
    env = dict(os.environ)
    env["INK_ROCM_DEVICE"] = str(device)
    p = subprocess.run(
        cmd,
        input="\n".join(stdin_lines) + "\n",
        text=True,
        capture_output=True,
        env=env,
        check=False,
    )
    if p.returncode != 0:
        raise RuntimeError(f"inkspren multistream failed (rc={p.returncode}): {p.stderr[-800:]}")
    out_ticks = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            out_ticks.append(json.loads(line))
    return out_ticks


def summarize_rollout(
    episode: dict[str, Any],
    out_ticks: list[dict[str, Any]],
    model_path: Path,
    tok_bin: Path,
) -> tuple[str, dict[str, Any]]:
    """Build compact channel-grouped transcript + mechanical stats."""
    all_ids: list[int] = []
    for t in out_ticks:
        for v in t.get("inputs", []):
            if v is not None:
                all_ids.append(int(v))
        for v in t.get("emitted", []):
            if v is not None:
                all_ids.append(int(v))
    uniq = sorted(set(all_ids))
    id_map = dict(zip(uniq, decode_tokens(uniq, model_path, tok_bin)))

    has_sys = any(len(t.get("inputs", [])) >= 4 for t in out_ticks)
    n_ch = 8 if has_sys else 7
    ch_names = ["user_in", "peer_in", "tool_in", "thinking", "user_out", "peer_out", "tool_call"]
    if has_sys:
        ch_names.append("system_in")
    streams: dict[int, list[str]] = {c: [] for c in range(n_ch)}
    active_counts = {c: 0 for c in range(n_ch)}
    sil_count = 0
    out_slots = 0

    for t in out_ticks:
        ins = t.get("inputs", [None, None, None])
        ems = t.get("emitted", [SILENCE_ID] * 4)
        for c in range(min(3, len(ins))):
            if ins[c] is not None and int(ins[c]) != SILENCE_ID:
                active_counts[c] += 1
                streams[c].append(id_map.get(int(ins[c]), f"[{ins[c]}]"))
        if has_sys and len(ins) >= 4 and ins[3] is not None and int(ins[3]) != SILENCE_ID:
            active_counts[7] += 1
            streams[7].append(id_map.get(int(ins[3]), f"[{ins[3]}]"))
        for idx, tid in enumerate(ems):
            c = 3 + idx
            out_slots += 1
            if int(tid) == SILENCE_ID:
                sil_count += 1
            else:
                active_counts[c] += 1
                streams[c].append(id_map.get(int(tid), f"[{tid}]"))

    lines = [f"Episode: {episode.get('id', 'unknown')} ({len(out_ticks)} ticks)"]
    order = ([7] if has_sys else []) + list(range(7))
    for c in order:
        txt = "".join(streams[c]).strip()
        if txt:
            lines.append(f"[{ch_names[c]} ({active_counts[c]} tok)]: {txt[:1500]}")
        else:
            lines.append(f"[{ch_names[c]} (0 tok)]: <silent>")

    stats = {
        "ticks": len(out_ticks),
        "silence_rate": round(sil_count / max(1, out_slots), 4),
        "active_by_ch": {ch_names[c]: active_counts[c] for c in order},
    }
    return "\n".join(lines), stats


def judge_rollout_albedo(
    *,
    episode_id: str,
    candidate_transcript: str,
    reference_transcript: str,
    judge_model: str,
    judge_effort: str = "low",
) -> dict[str, Any]:
    base_url, token = load_albedo_daemon()
    prompt = (
        "You are evaluating a 7-channel full-duplex multistream LLM rollout.\n"
        "Channels: user_in, peer_in, tool_in (inputs); thinking, user_out, peer_out, tool_call (model outputs).\n"
        "In continuous framing, <THK> and <TXT> open once at t=0 and stream across silence without <EOM> spam.\n\n"
        f"=== REFERENCE ROLLOUT (teacher) ===\n{reference_transcript[:4000]}\n\n"
        f"=== CANDIDATE ROLLOUT (autonomous model) ===\n{candidate_transcript[:4000]}\n\n"
        "Score the candidate on 0..5 for each axis (5 = excellent, 0 = broken/gibberish) and overall 0..10.\n"
        "Respond ONLY with strict JSON:\n"
        '{\n'
        '  "causality_turn_taking": 0..5,\n'
        '  "channel_discipline": 0..5,\n'
        '  "duplex_parallelism": 0..5,\n'
        '  "coherence_quality": 0..5,\n'
        '  "overall_10": 0..10,\n'
        '  "reasoning": "<1-3 concise sentences>"\n'
        '}'
    )
    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 512,
    }
    if judge_effort:
        payload["reasoning_effort"] = judge_effort
    req = urllib.request.Request(
        f"{base_url}/extensions/proxy/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120.0) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    content = body["choices"][0]["message"]["content"]
    parsed = _extract_json_obj(content)
    parsed["episode_id"] = episode_id
    parsed["judge_model"] = judge_model
    return parsed


def select_stratified(path: Path, limit: int) -> list[dict[str, Any]]:
    eps = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    if limit <= 0 or limit >= len(eps):
        return eps
    by_src: dict[str, list[dict[str, Any]]] = {}
    for ep in eps:
        src = str(ep.get("id", "unknown")).split(":")[0]
        by_src.setdefault(src, []).append(ep)
    picked: list[dict[str, Any]] = []
    keys = sorted(by_src.keys())
    idx = 0
    while len(picked) < limit:
        added = False
        for k in keys:
            if idx < len(by_src[k]) and len(picked) < limit:
                picked.append(by_src[k][idx])
                added = True
        if not added:
            break
        idx += 1
    return picked


def main() -> None:
    ap = argparse.ArgumentParser(description="Free-running multistream rollout + Albedo LLM judge")
    ap.add_argument("--adapter", type=Path, default=None, help=".imsa adapter (omit for --base)")
    ap.add_argument("--eval-jsonl", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_IQ3_GGUF)
    ap.add_argument("--inkspren-bin", type=Path, default=DEFAULT_INKSPREN_BIN)
    ap.add_argument("--tokenize-bin", type=Path, default=DEFAULT_TOKENIZE_BIN)
    ap.add_argument("--device", type=int, default=1)
    ap.add_argument("--limit", type=int, default=8)
    ap.add_argument("--max-ticks", type=int, default=384)
    ap.add_argument("--greedy", action="store_true", help="Use greedy decoding instead of fixed-seed sampling")
    ap.add_argument("--temp", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--silence-penalty", type=float, default=0.0)
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--judge-effort", default="low")
    ap.add_argument("--no-judge", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="JSONL audit output path")
    args = ap.parse_args()

    eps = select_stratified(args.eval_jsonl, args.limit)
    print(
        f"[eval_albedo] adapter={args.adapter or 'BASE'} | {len(eps)} episodes "
        f"(max_ticks={args.max_ticks}) | judge={'OFF' if args.no_judge else args.judge_model}",
        flush=True,
    )
    records = []
    for i, ep in enumerate(eps, 1):
        t0 = time.monotonic()
        ep_id = str(ep.get("id", f"ep_{i}"))
        out_ticks = run_free_rollout(
            inkspren_bin=args.inkspren_bin,
            model_path=args.model,
            adapter_path=args.adapter,
            episode=ep,
            max_ticks=args.max_ticks,
            device=args.device,
            greedy=args.greedy,
            temp=args.temp,
            top_p=args.top_p,
            seed=args.seed + i,
            silence_penalty=args.silence_penalty,
        )
        cand_txt, stats = summarize_rollout(ep, out_ticks, args.model, args.tokenize_bin)
        # Build teacher reference transcript from episode's ground-truth targets
        ref_ticks = [
            {"inputs": t["inputs"], "emitted": t["teacher"]}
            for t in ep["ticks"][: args.max_ticks]
        ]
        ref_txt, _ = summarize_rollout(ep, ref_ticks, args.model, args.tokenize_bin)

        rec: dict[str, Any] = {
            "episode_id": ep_id,
            "stats": stats,
            "rollout_s": round(time.monotonic() - t0, 2),
        }
        if not args.no_judge:
            verdict = judge_rollout_albedo(
                episode_id=ep_id,
                candidate_transcript=cand_txt,
                reference_transcript=ref_txt,
                judge_model=args.judge_model,
                judge_effort=args.judge_effort,
            )
            rec["judge"] = verdict
            print(
                f"[{i}/{len(eps)}] {ep_id}: overall={verdict.get('overall_10')}/10 "
                f"caus={verdict.get('causality_turn_taking')}/5 ch={verdict.get('channel_discipline')}/5 "
                f"par={verdict.get('duplex_parallelism')}/5 qual={verdict.get('coherence_quality')}/5 "
                f"sil={stats['silence_rate']:.2f} ({rec['rollout_s']:.1f}s)",
                flush=True,
            )
        else:
            print(
                f"[{i}/{len(eps)}] {ep_id}: sil={stats['silence_rate']:.2f} "
                f"active={stats['active_by_ch']} ({rec['rollout_s']:.1f}s)",
                flush=True,
            )
        rec["candidate_transcript"] = cand_txt
        records.append(rec)

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
    if not args.no_judge and records:
        avg_ov = sum(float(r["judge"].get("overall_10", 0)) for r in records) / len(records)
        print(f"[eval_albedo] MEAN overall_10 = {avg_ov:.2f}/10 across {len(records)} episodes", flush=True)


if __name__ == "__main__":
    main()

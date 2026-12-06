#!/usr/bin/env python3
"""Albedo-backed LLM-as-a-judge grader with full reasoning audit logs.

Used for free-form / multi-entity benchmarks (HLE-Diamond, DeepSearchQA,
BrowseComp) where exact string match under-grades semantically equivalent
answers. Every invocation appends a complete audit record (question, expected,
full model output, judge model, verdict, score, extracted answer, and verbatim
judge reasoning) to `benchmarks/results/judge_audit_<suite>.jsonl` for
postmortem inspection.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
RESULTS_DIR = REPO_ROOT / "benchmarks" / "results"
DEFAULT_JUDGE_MODEL = "codex/gpt-6.2-sol"


def load_albedo_daemon() -> tuple[str, str]:
    daemon_path = Path.home() / ".albedo" / "daemon.json"
    info = json.loads(daemon_path.read_text(encoding="utf-8"))
    port = info["port"]
    token = info.get("token") or info.get("auth_token") or info.get("bearer_token")
    if not token:
        raise RuntimeError(f"no bearer token found in {daemon_path}")
    return f"http://127.0.0.1:{port}", str(token)


def _suite_rubric(suite: str) -> str:
    s = suite.lower()
    if "hle" in s:
        return (
            "Grade according to Humanity's Last Exam (HLE) equivalence rules:\n"
            "- The candidate's final answer must be semantically and factually equivalent to the reference answer.\n"
            "- Ignore LaTeX formatting, whitespace, unit notation, or equivalent phrasing.\n"
            "- Do NOT give partial credit for vague, hedging, or merely adjacent concepts; the specific core answer must match."
        )
    if "deepsearch" in s:
        return (
            "Grade according to DeepSearchQA equivalence rules:\n"
            "- If the reference answer is a single entity/fact, the candidate's final answer must clearly identify that exact entity/fact (allowing standard aliases/formatting).\n"
            "- If the reference answer is a list/set of multiple items, ALL reference items must be present in the candidate's final answer without contradicting extras."
        )
    if "browsecomp" in s:
        return (
            "Grade according to OpenAI BrowseComp equivalence rules:\n"
            "- The candidate's final answer must match the reference answer (allowing trivial formatting differences like date ranges '1988-96' vs '1988–1996', punctuation, or full vs abbreviated names).\n"
            "- If the candidate gives a wrong entity, wrong number, or fails to commit to the answer, mark incorrect."
        )
    return (
        "Grade strict factual equivalence between the candidate's final answer and the reference answer. "
        "Ignore minor formatting differences, but require exact factual agreement."
    )


def _extract_json_obj(text: str) -> dict[str, Any]:
    text = text.strip()
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if m:
        text = m.group(1)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    return json.loads(text)


def judge_answer(
    *,
    suite: str,
    task_id: str,
    question: str,
    expected: str,
    output_text: str,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_effort: str = "low",
    audit_path: Path | None = None,
    timeout_s: float = 120.0,
) -> dict[str, Any]:
    """Grade one candidate answer via local albedo proxy and log full audit record."""
    base_url, token = load_albedo_daemon()
    rubric = _suite_rubric(suite)
    prompt = (
        "You are an impartial, strict benchmark grader.\n\n"
        f"{rubric}\n\n"
        f"=== QUESTION ===\n{question.strip()[:4000]}\n\n"
        f"=== REFERENCE ANSWER ===\n{expected.strip()}\n\n"
        f"=== CANDIDATE RESPONSE ===\n{output_text.strip()[:8000]}\n\n"
        "Respond ONLY with a single strict JSON object with these exact keys:\n"
        '{\n'
        '  "extracted_answer": "<short exact final answer extracted from candidate, or empty string>",\n'
        '  "correct": true or false,\n'
        '  "score": 1.0 or 0.0,\n'
        '  "reasoning": "<concise 1-3 sentence explanation of why it matches or fails>"\n'
        '}'
    )
    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": 1024,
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
    t0 = time.monotonic()
    raw_content = ""
    err_str = ""
    parsed: dict[str, Any] = {}
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        msg = (data.get("choices") or [{}])[0].get("message") or {}
        raw_content = str(msg.get("content") or "").strip()
        parsed = _extract_json_obj(raw_content)
    except Exception as exc:
        err_str = str(exc)

    wall_s = round(time.monotonic() - t0, 3)
    correct = bool(parsed.get("correct", False)) if not err_str else False
    try:
        score = float(parsed.get("score", 1.0 if correct else 0.0))
    except Exception:
        score = 1.0 if correct else 0.0
    extracted = str(parsed.get("extracted_answer", "")).strip()
    reasoning = str(parsed.get("reasoning", "")).strip() or (f"judge_error: {err_str}" if err_str else "")

    result = {
        "judge_model": judge_model,
        "judge_passed": correct,
        "judge_score": score,
        "judge_extracted": extracted,
        "judge_reasoning": reasoning,
        "judge_wall_s": wall_s,
        "judge_error": err_str,
    }

    audit_file = audit_path or (RESULTS_DIR / f"judge_audit_{re.sub(r'[^a-zA-Z0-9._-]+', '_', suite)}.jsonl")
    audit_file.parent.mkdir(parents=True, exist_ok=True)
    audit_row = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "suite": suite,
        "task": task_id,
        "question": question,
        "expected": expected,
        "output_text": output_text,
        **result,
        "raw_judge_response": raw_content,
    }
    with audit_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

    return result


def main() -> int:
    ap = argparse.ArgumentParser(description="Smoke-test or regrade benchmark JSONL via albedo LLM judge")
    ap.add_argument("--suite", required=True)
    ap.add_argument("--task-id", default="manual_check")
    ap.add_argument("--question", required=True)
    ap.add_argument("--expected", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
    ap.add_argument("--judge-effort", default="low")
    args = ap.parse_args()
    res = judge_answer(
        suite=args.suite,
        task_id=args.task_id,
        question=args.question,
        expected=args.expected,
        output_text=args.output,
        judge_model=args.judge_model,
        judge_effort=args.judge_effort,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

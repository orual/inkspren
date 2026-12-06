#!/usr/bin/env python3
"""Ingest millisecond-timed full-duplex ASR dialogue transcripts (`1f/interactspeech`) into 7-channel IR.

Preserves REAL millisecond-derived overlap & interruption timing:
- When a turn B (`user` or `assistant`) starts at `start_ms(B) < end_ms(A)`
  while the opposite speaker's turn A is still in flight, we compute the exact
  causal fraction:
      frac = clamp((start_ms(B) - start_ms(A)) / max(1, end_ms(A) - start_ms(A)), 0.10, 0.95)
  and attach `Dependency(A, mode="after_fraction", fraction=frac)`, tagging it
  as `"user_interrupt"` or `"model_interrupt"`!
- When `start_ms(B) >= end_ms(A)`, we attach `Dependency(A, mode="after_end")`.
- Enforces 100% hard causality verification via `schedule_asap`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from causality import schedule_asap
from schema import Dependency, Episode, Span, write_episodes_jsonl


def _extract_transcript(turn: dict[str, Any]) -> str:
    txt = turn.get("text")
    if isinstance(txt, str) and txt.strip():
        return txt.strip()
    for key in ("audio_in", "audio_out"):
        blk = turn.get(key)
        if isinstance(blk, dict):
            src = blk.get("source")
            if isinstance(src, dict):
                tr = src.get("transcript")
                if isinstance(tr, str) and tr.strip():
                    return tr.strip()
    return ""


def record_to_episode(ep_id: str, rec: dict[str, Any], category: str) -> Episode | None:
    turns = rec.get("turns") or []
    if len(turns) < 2:
        return None

    # Normalize turns with timestamps & transcripts, sorted by start_ms.
    parsed: list[tuple[int, int, str, str]] = []
    for t in turns:
        role = str(t.get("role") or "").lower()
        if role not in ("user", "assistant"):
            continue
        text = _extract_transcript(t)
        if not text:
            continue
        s_ms = int(t.get("start_ms") or 0)
        e_ms = int(t.get("end_ms") or (s_ms + 1000))
        if e_ms <= s_ms:
            e_ms = s_ms + 500
        parsed.append((s_ms, e_ms, role, text))

    parsed.sort(key=lambda x: (x[0], 0 if x[2] == "user" else 1))
    # Drop any leading assistant turn before the first user turn so causality holds.
    while parsed and parsed[0][2] != "user":
        parsed.pop(0)
    if len(parsed) < 2:
        return None

    spans: list[Span] = []
    u_i = 0
    o_i = 0
    last_user: tuple[str, int, int] | None = None  # (span_id, start_ms, end_ms)
    last_asst: tuple[str, int, int] | None = None
    n_user_interrupts = 0
    n_model_interrupts = 0

    for s_ms, e_ms, role, text in parsed:
        if role == "user":
            sid = f"u{u_i}"
            u_i += 1
            deps: list[Dependency] = []
            tags: list[str] = ["duplex_asr"]
            if last_asst is not None:
                a_id, a_s, a_e = last_asst
                if s_ms < a_e:
                    frac = (s_ms - a_s) / max(1, a_e - a_s)
                    frac = round(min(0.95, max(0.10, frac)), 2)
                    deps.append(Dependency(a_id, mode="after_fraction", fraction=frac))
                    tags.append("user_interrupt")
                    n_user_interrupts += 1
                else:
                    deps.append(Dependency(a_id, mode="after_end"))
            spans.append(
                Span(
                    id=sid,
                    channel="user_input",
                    kind="text",
                    content=text,
                    eom=True,
                    depends_on=deps,
                    tags=tags,
                )
            )
            last_user = (sid, s_ms, e_ms)
        else:
            if last_user is None:
                continue
            sid = f"uo{o_i}"
            o_i += 1
            u_id, u_s, u_e = last_user
            deps = []
            tags = ["duplex_asr"]
            if s_ms < u_e:
                frac = (s_ms - u_s) / max(1, u_e - u_s)
                frac = round(min(0.95, max(0.10, frac)), 2)
                deps.append(Dependency(u_id, mode="after_fraction", fraction=frac))
                tags.append("model_interrupt")
                n_model_interrupts += 1
            else:
                deps.append(Dependency(u_id, mode="after_end"))
            spans.append(
                Span(
                    id=sid,
                    channel="user_output",
                    kind="text",
                    content=text,
                    eom=True,
                    depends_on=deps,
                    tags=tags,
                )
            )
            last_asst = (sid, s_ms, e_ms)

    if not any(s.is_input for s in spans) or not any(s.is_output for s in spans):
        return None

    ep = Episode(
        id=f"interactspeech:{ep_id}",
        source="interactspeech",
        spans=spans,
        source_meta={
            "category": category,
            "num_turns": len(spans),
            "user_interrupts": n_user_interrupts,
            "model_interrupts": n_model_interrupts,
        },
    )
    schedule_asap(ep)
    return ep


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest timed duplex ASR transcripts (1f/interactspeech)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=2000)
    ap.add_argument("--english-only", action="store_true", default=True)
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("1f/interactspeech", split="train", streaming=True)
    episodes: list[Episode] = []
    u_int = 0
    m_int = 0
    for idx, row in enumerate(ds):
        cat = str(row.get("category") or "")
        if args.english_only and "english" not in cat.lower():
            continue
        try:
            rec = json.loads(row["record_json"])
            ep = record_to_episode(str(row.get("id") or idx), rec, cat)
        except Exception:
            continue
        if ep is not None:
            episodes.append(ep)
            u_int += ep.source_meta["user_interrupts"]
            m_int += ep.source_meta["model_interrupts"]
            if args.max_episodes and len(episodes) >= args.max_episodes:
                break

    n = write_episodes_jsonl(args.out, episodes)
    print(
        f"Wrote {n} interactspeech duplex-ASR IR episodes to {args.out} "
        f"(user_interrupts={u_int}, model_interrupts={m_int})"
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ingest JonasGeiping/stream-data into model-agnostic 7-channel IR episodes.

The raw parquet has 10 aligned grid columns:
  User, Output, Analytical, Skeptical, Intuitive, Between, Curious, Void, Instinct, Synthesis

We map this cleanly into our canonical 7-channel IR:
- Contiguous ``User`` runs -> ``user_input`` spans
- Contiguous ``Output`` runs -> ``user_output`` spans
- Grounded cognitive streams (``Synthesis``, ``Analytical``, ``Skeptical`` —
  dropping poetic noise like ``Void``/``Between``) -> ``thinking`` spans,
  aligned to the same grid windows so ``thinking`` and ``user_output`` overlap
  in parallel (``think_while_talk``) while strictly obeying causality (no output
  before the first ``User`` token arrives; each turn's output/thinking depends
  on the ``User`` turn that precedes it).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from causality import schedule_asap
from schema import Dependency, Episode, Span, write_episodes_jsonl

GROUNDED_COGNITIVE_COLS = ("Synthesis", "Analytical", "Skeptical")


def _is_silence(val: Any) -> bool:
    if val is None:
        return True
    s = str(val).strip()
    return not s or s in ("-", "—", "–", "[silence]", "<silence>", "None", "null")


def _group_runs(seq: list[str], max_gap: int = 2) -> list[tuple[int, int, str]]:
    """Group non-silent phrases separated by at most ``max_gap`` silent rows."""
    runs: list[tuple[int, int, str]] = []
    cur_start: int | None = None
    cur_end: int = -1
    cur_words: list[str] = []

    for i, raw in enumerate(seq):
        if not _is_silence(raw):
            word = str(raw).strip()
            if cur_start is None:
                cur_start = i
                cur_end = i
                cur_words = [word]
            elif i - cur_end <= max_gap + 1:
                cur_end = i
                cur_words.append(word)
            else:
                runs.append((cur_start, cur_end, " ".join(cur_words)))
                cur_start = i
                cur_end = i
                cur_words = [word]
    if cur_start is not None:
        runs.append((cur_start, cur_end, " ".join(cur_words)))
    return runs


def row_to_episode(idx: int, row: dict[str, Any]) -> Episode | None:
    user_col = row.get("User") or []
    out_col = row.get("Output") or []
    if not isinstance(user_col, list) or not isinstance(out_col, list):
        return None

    user_runs = _group_runs(user_col, max_gap=2)
    out_runs = _group_runs(out_col, max_gap=2)
    if not user_runs or not out_runs:
        return None

    first_user_start = user_runs[0][0]
    # Keep only Output runs that start strictly after the first User utterance begins.
    out_runs = [r for r in out_runs if r[0] > first_user_start]
    if not out_runs:
        return None

    # Build a timeline of (grid_start, kind, grid_end, text) for User and Output.
    events: list[tuple[int, str, int, str]] = []
    for s, e, txt in user_runs:
        events.append((s, "user", e, txt))
    for s, e, txt in out_runs:
        events.append((s, "output", e, txt))
    events.sort(key=lambda x: (x[0], 0 if x[1] == "user" else 1))

    cog_cols = {c: (row.get(c) or []) for c in GROUNDED_COGNITIVE_COLS}

    spans: list[Span] = []
    last_user_id: str | None = None
    last_out_ids: list[str] = []
    u_idx = 0
    o_idx = 0

    for g_start, kind, g_end, txt in events:
        if kind == "user":
            uid = f"u{u_idx}"
            u_idx += 1
            deps = [Dependency(x) for x in last_out_ids]
            spans.append(
                Span(
                    id=uid,
                    channel="user_input",
                    kind="text",
                    content=txt,
                    eom=True,
                    depends_on=deps,
                )
            )
            last_user_id = uid
        else:
            if last_user_id is None:
                continue
            oid = f"uo{o_idx}"
            tid = f"th{o_idx}"
            o_idx += 1

            # Extract grounded cognitive thought covering [g_start..g_end]
            # (strictly after the preceding user input started).
            think_parts: list[str] = []
            for cname in GROUNDED_COGNITIVE_COLS:
                col = cog_cols[cname]
                words = [
                    str(col[i]).strip()
                    for i in range(max(first_user_start + 1, g_start), min(len(col), g_end + 1))
                    if not _is_silence(col[i])
                ]
                if words:
                    think_parts.append(" ".join(words))

            deps = [Dependency(last_user_id)]
            turn_ids: list[str] = []
            if think_parts:
                spans.append(
                    Span(
                        id=tid,
                        channel="thinking",
                        kind="thinking",
                        content="; ".join(think_parts),
                        eom=True,
                        depends_on=list(deps),
                        tags=["think_while_talk"],
                    )
                )
                turn_ids.append(tid)

            spans.append(
                Span(
                    id=oid,
                    channel="user_output",
                    kind="text",
                    content=txt,
                    eom=True,
                    depends_on=list(deps),
                    tags=["think_while_talk"] if think_parts else [],
                )
            )
            turn_ids.append(oid)
            last_out_ids = turn_ids

    if not any(s.is_output for s in spans):
        return None

    ep = Episode(
        id=f"stream_data:{row.get('id', f'row_{idx:05d}')}",
        source="stream_data",
        spans=spans,
        source_meta={
            "row_index": idx,
            "source_dir": row.get("source_dir"),
            "num_user_turns": u_idx,
            "num_output_turns": o_idx,
        },
    )
    schedule_asap(ep)
    return ep


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest JonasGeiping/stream-data into 7-channel IR")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--cache-dir", type=Path, default=Path("data/multistream/raw"))
    ap.add_argument("--max-episodes", type=int, default=500, help="0 = all")
    args = ap.parse_args()

    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = hf_hub_download(
        repo_id="JonasGeiping/stream-data",
        filename="raw/train.parquet",
        repo_type="dataset",
        local_dir=str(args.cache_dir / "stream-data"),
    )
    table = pq.read_table(parquet_path)
    cols = table.column_names
    print(f"Loaded stream-data raw/train.parquet: {table.num_rows} rows")

    episodes: list[Episode] = []
    for idx in range(table.num_rows):
        row = {c: table[c][idx].as_py() for c in cols}
        ep = row_to_episode(idx, row)
        if ep is not None:
            episodes.append(ep)
            if args.max_episodes and len(episodes) >= args.max_episodes:
                break

    n = write_episodes_jsonl(args.out, episodes)
    print(f"Wrote {n} stream-data IR episodes to {args.out}")


if __name__ == "__main__":
    main()

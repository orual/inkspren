#!/usr/bin/env python3
"""Ingest open chat, reasoning-chat, and full-duplex dialogue datasets into 7-channel IR.

Supported sources:
1. ``dolphin-r1`` (``QuixiAI/dolphin-r1``, config ``reasoning-deepseek``):
   Natural conversational chat with explicit ``reasoning`` (mapped to ``thinking``)
   and ``answer`` (mapped to ``user_output``), overlapped in parallel!
2. ``duplexgen`` (``DuplexGen/duplexgen-corpus``, configs ``INT_dialogues``,
   ``NEG_dialogues``, ``PER_dialogues``):
   Spoken full-duplex multi-turn human-AI dialogues with disfluencies and
   natural turn-taking/interruptions.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from causality import schedule_asap
from schema import Dependency, Episode, Span, write_episodes_jsonl


def ingest_dolphin_r1(max_episodes: int = 500) -> list[Episode]:
    from datasets import load_dataset

    ds = load_dataset("QuixiAI/dolphin-r1", "reasoning-deepseek", split="train", streaming=True)
    episodes: list[Episode] = []
    for idx, row in enumerate(ds):
        msgs = row.get("messages") or []
        reasoning = str(row.get("reasoning") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not msgs or not answer:
            continue

        system_parts: list[str] = []
        user_turns: list[str] = []
        for m in msgs:
            role = str(m.get("role") or "").lower()
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            if role == "system":
                system_parts.append(content)
            elif role == "user":
                user_turns.append(content)
        if not user_turns:
            continue

        spans: list[Span] = [
            Span(id="u0", channel="user_input", kind="text", content=user_turns[0], eom=True, depends_on=[])
        ]
        if reasoning:
            spans.append(
                Span(
                    id="th0",
                    channel="thinking",
                    kind="thinking",
                    content=reasoning,
                    eom=True,
                    depends_on=[Dependency("u0")],
                    tags=["think_while_talk"],
                )
            )
            # Start user_output shortly after thinking begins (think-while-talk!).
            uo_deps = [Dependency("u0"), Dependency("th0", mode="after_start", offset=6)]
        else:
            uo_deps = [Dependency("u0")]

        spans.append(
            Span(
                id="uo0",
                channel="user_output",
                kind="text",
                content=answer,
                eom=True,
                depends_on=uo_deps,
                tags=["think_while_talk"] if reasoning else [],
            )
        )
        ep = Episode(
            id=f"dolphin_r1:{idx:06d}",
            source="dolphin_r1",
            system_context="\n\n".join(system_parts) if system_parts else None,
            spans=spans,
            source_meta={"model": row.get("model", "deepseek-reasoner")},
        )
        schedule_asap(ep)
        episodes.append(ep)
        if max_episodes and len(episodes) >= max_episodes:
            break
    return episodes


def ingest_duplexgen(configs: tuple[str, ...] = ("INT_dialogues", "NEG_dialogues"), max_per_config: int = 200) -> list[Episode]:
    from datasets import load_dataset

    episodes: list[Episode] = []
    for cfg in configs:
        ds = load_dataset("DuplexGen/duplexgen-corpus", cfg, split="train", streaming=True)
        taken = 0
        for idx, row in enumerate(ds):
            history = row.get("history") or []
            if not isinstance(history, list) or len(history) < 2:
                continue
            spans: list[Span] = []
            last_in: str | None = None
            last_out: str | None = None
            u_i = 0
            o_i = 0
            for turn in history:
                role = str(turn.get("role") or "").lower()
                text = str(turn.get("content") or "").strip()
                if not text:
                    continue
                if role == "user":
                    uid = f"u{u_i}"
                    u_i += 1
                    deps = [Dependency(last_out)] if last_out else []
                    spans.append(Span(id=uid, channel="user_input", kind="text", content=text, eom=True, depends_on=deps))
                    last_in = uid
                elif role == "assistant":
                    if last_in is None:
                        # Skip opening assistant greeting before first user turn so causality invariant holds.
                        continue
                    oid = f"uo{o_i}"
                    o_i += 1
                    spans.append(
                        Span(
                            id=oid,
                            channel="user_output",
                            kind="text",
                            content=text,
                            eom=True,
                            depends_on=[Dependency(last_in)],
                            tags=["spoken_duplex"],
                        )
                    )
                    last_out = oid
            if not any(s.is_input for s in spans) or not any(s.is_output for s in spans):
                continue
            ep = Episode(
                id=f"duplexgen:{cfg}:{row.get('example_id', idx)}",
                source="duplexgen",
                system_context=str(row.get("context") or "").strip() or None,
                spans=spans,
                source_meta={"config": cfg, "scenario": row.get("scenario"), "style": row.get("style")},
            )
            schedule_asap(ep)
            episodes.append(ep)
            taken += 1
            if max_per_config and taken >= max_per_config:
                break
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest open chat & full-duplex dialogue datasets into 7-channel IR")
    ap.add_argument("source", choices=("dolphin_r1", "duplexgen"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-episodes", type=int, default=500)
    args = ap.parse_args()

    if args.source == "dolphin_r1":
        eps = ingest_dolphin_r1(max_episodes=args.max_episodes)
    else:
        eps = ingest_duplexgen(max_per_config=max(1, args.max_episodes // 2))
    n = write_episodes_jsonl(args.out, eps)
    print(f"Wrote {n} {args.source} IR episodes to {args.out}")


if __name__ == "__main__":
    main()

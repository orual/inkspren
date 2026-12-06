#!/usr/bin/env python3
"""Unit tests for the multi-stream IR, scrubber, causality verifier, and renderer."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from causality import schedule_asap, verify_causality
from render import INKLING_NATIVE, NativeInksprenTokenizer, render_episode
from schema import Dependency, Episode, Span
from scrub import scrub_text


class _DummyTokenizer:
    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        return [100 + (i % 50) for i in range(max(1, len(text.split())))]

    def close(self) -> None:
        pass


def test_scrub() -> None:
    s = "key=sk-proj-abcdefghijklmnopqrstuvwxyz123456 at /home/orual/secret email foo@bar.com"
    out = scrub_text(s)
    assert "sk-proj-" not in out
    assert "/home/orual" not in out
    assert "/home/user" in out
    assert "foo@bar.com" not in out


def test_causality_rejects_violations() -> None:
    # 1. Output before input
    ep = Episode(
        id="bad_early_out",
        source="test",
        spans=[
            Span("u0", "user_input", "text", "hello", start_tick=5, end_tick=9),
            Span("uo0", "user_output", "text", "hi", start_tick=2, end_tick=4),
        ],
    )
    rep = verify_causality(ep, {"u0": 5, "uo0": 3})
    assert not rep.ok
    assert any(v.code == "output_before_input" for v in rep.violations)

    # 2. Same-tick causal dependency violation (must be >= end + 1 when eom=False or allow_eom_overlap=False!)
    ep2 = Episode(
        id="bad_same_tick",
        source="test",
        spans=[
            Span("u0", "user_input", "text", "check", eom=False, start_tick=0, end_tick=4),
            Span(
                "tc0",
                "tool_calls",
                "tool_call",
                {"name": "ls", "arguments": {}, "call_id": "c1"},
                depends_on=[Dependency("u0")],
                start_tick=4,  # VIOLATION: u0 ends at 4 with no EOM delimiter, so earliest is 5!
                end_tick=6,
            ),
        ],
    )
    rep2 = verify_causality(ep2, {"u0": 5, "tc0": 3})
    assert not rep2.ok
    assert any(v.code == "causal_violation" for v in rep2.violations)

    # 3. Tool result arriving before tool call finishes
    ep3 = Episode(
        id="bad_tool_order",
        source="test",
        spans=[
            Span("u0", "user_input", "text", "run", start_tick=0, end_tick=2),
            Span(
                "tc0",
                "tool_calls",
                "tool_call",
                {"name": "sh", "arguments": {}, "call_id": "c1"},
                depends_on=[Dependency("u0")],
                start_tick=3,
                end_tick=8,
            ),
            Span(
                "tr0",
                "tool_input",
                "tool_result",
                {"name": "sh", "call_id": "c1", "content": "ok", "is_error": False},
                start_tick=7,  # VIOLATION: tc0 ends at 8!
                end_tick=9,
            ),
        ],
    )
    rep3 = verify_causality(ep3, {"u0": 3, "tc0": 6, "tr0": 3})
    assert not rep3.ok
    assert any(v.code == "tool_result_before_call" for v in rep3.violations)


def test_asap_parallel_talk_while_work() -> None:
    ep = Episode(
        id="parallel_ok",
        source="test",
        spans=[
            Span("u0", "user_input", "text", "Check git status and summarize"),
            Span("th0", "thinking", "thinking", "Need git status; let user know I'm checking.", depends_on=[Dependency("u0")]),
            Span("uo0", "user_output", "text", "Checking git status now...", eom=False, depends_on=[Dependency("u0")]),
            Span(
                "tc0",
                "tool_calls",
                "tool_call",
                {"name": "shell", "arguments": {"cmd": "git status"}, "call_id": "c1"},
                depends_on=[Dependency("u0")],
            ),
            Span(
                "tr0",
                "tool_input",
                "tool_result",
                {"name": "shell", "call_id": "c1", "content": "clean", "is_error": False},
                depends_on=[Dependency("tc0")],
            ),
            Span("uo1", "user_output", "text", "Working tree is clean.", depends_on=[Dependency("tr0")]),
        ],
    )
    schedule_asap(ep)
    rep = verify_causality(ep)
    assert rep.ok, rep.violations
    assert rep.stats.talk_while_work_ticks > 0
    assert rep.stats.think_while_talk_ticks > 0

    # Render with dummy tokenizer
    rec = render_episode(ep, _DummyTokenizer(), profile=INKLING_NATIVE)
    assert rec["num_ticks"] > 0
    assert len(rec["ticks"]) == rec["num_ticks"]

    # Also test with real native inkspren tokenizer if present
    try:
        with NativeInksprenTokenizer() as tk:
            rec_native = render_episode(ep, tk, profile=INKLING_NATIVE)
            assert rec_native["num_ticks"] > 0
            # Verify first input token is <|message_user|> (200000)
            assert rec_native["ticks"][0]["inputs"][0] == 200000
    except FileNotFoundError:
        pass


if __name__ == "__main__":
    test_scrub()
    test_causality_rejects_violations()
    test_asap_parallel_talk_while_work()
    print("ALL TESTS PASSED")

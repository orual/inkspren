"""Hard causality verifier and programmatic ASAP parallel scheduler.

Enforces the exact causal invariant of Inkspren's 7-channel multistream engine:
- At tick ``t``, every active row attends ONLY to non-silent keys from ticks
  ``< t`` plus itself — never to sibling channels from the same tick ``t``.
- Therefore, if span B causally depends on span A finishing, B MUST satisfy
  ``B.start_tick >= A.end_tick + 1`` (where ``end_tick`` is inclusive:
  ``end_tick = start_tick + length - 1``).
- For streaming / partial-info dependencies (``after_start`` or
  ``after_fraction``), B MUST start at least 1 tick after the required prefix
  token of A has arrived.
"""

from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Mapping

from schema import CHANNELS, INPUT_CHANNELS, OUTPUT_CHANNELS, Dependency, Episode, Span


@dataclass
class Violation:
    code: str
    span_id: str
    message: str


@dataclass
class ParallelismStats:
    total_ticks: int = 0
    active_output_ticks: int = 0
    multi_output_ticks: int = 0
    talk_while_work_ticks: int = 0  # user_output + (tool_calls or tool_input or agent_msg_*)
    think_while_talk_ticks: int = 0  # thinking + user_output
    parallel_tool_ticks: int = 0  # tool_calls overlapping with tool_input or another active tool
    output_density: float = 0.0  # non-silent output tokens / (4 * total_ticks)


@dataclass
class CausalityReport:
    ok: bool
    violations: list[Violation] = field(default_factory=list)
    stats: ParallelismStats = field(default_factory=ParallelismStats)


def estimate_token_length(span: Span) -> int:
    """Fast model-agnostic token-length heuristic (~4 chars/token + framing).

    Used when scheduling before a concrete model tokenizer is bound. When a
    concrete renderer is available, pass exact token lengths instead.
    """
    if isinstance(span.content, str):
        text = span.content
    elif isinstance(span.content, dict):
        parts = [str(v) for v in span.content.values() if v is not None]
        text = " ".join(parts)
    else:
        text = str(span.content)
    # ~3.8 chars per BPE token on average, plus 2 tokens for framing/EOM.
    base = max(1, math.ceil(len(text) / 3.8))
    framing = 2 if span.eom else 1
    if span.kind in ("tool_call", "tool_result"):
        framing += 3
    return base + framing


def _required_start_tick(
    dep: Dependency,
    src: Span,
    src_len: int,
    *,
    target: Span | None = None,
    allow_eom_overlap: bool = True,
) -> int:
    assert src.start_tick is not None and src.end_tick is not None
    if dep.mode == "after_end":
        # Engine 1-tick cross-channel causal lag + any explicit latency offset.
        # When `allow_eom_overlap` is enabled and `src` ends with an EOM
        # delimiter (and isn't a tool_call whose parser needs EOM before exec),
        # the dependent channel may start on `src.end_tick` (overlapping the
        # delimiter, strictly 1 tick after the last content token of `src`).
        can_overlap_eom = (
            allow_eom_overlap
            and src.eom
            and src_len >= 2
            and not (target is not None and target.kind == "tool_result" and src.kind == "tool_call")
        )
        effective_end = src.end_tick - 1 if can_overlap_eom else src.end_tick
        return effective_end + 1 + max(0, dep.offset)
    if dep.mode == "after_start":
        return src.start_tick + max(1, dep.offset)
    if dep.mode == "after_fraction":
        frac = min(1.0, max(0.01, dep.fraction))
        prefix_ticks = max(1, math.ceil(frac * src_len))
        return src.start_tick + prefix_ticks + max(0, dep.offset)
    raise ValueError(f"unknown dependency mode: {dep.mode!r}")


def verify_causality(
    episode: Episode,
    token_lengths: Mapping[str, int] | None = None,
    *,
    allow_eom_overlap: bool = True,
) -> CausalityReport:
    """Verify all causal, channel-exclusivity, and tool/peer ordering invariants."""
    violations: list[Violation] = []
    if not episode.spans:
        return CausalityReport(
            ok=False,
            violations=[Violation("empty_episode", "", "episode has no spans")],
        )

    try:
        by_id = episode.span_map()
    except ValueError as exc:
        return CausalityReport(
            ok=False, violations=[Violation("duplicate_id", "", str(exc))]
        )

    lengths: dict[str, int] = {}
    for s in episode.spans:
        n = (
            int(token_lengths[s.id])
            if token_lengths is not None and s.id in token_lengths
            else estimate_token_length(s)
        )
        if n <= 0:
            violations.append(Violation("zero_length", s.id, f"span length must be > 0, got {n}"))
            n = 1
        lengths[s.id] = n

    # 1. Check all spans are scheduled and end_tick matches start_tick + len - 1.
    for s in episode.spans:
        if s.start_tick is None or s.end_tick is None:
            violations.append(
                Violation("unscheduled", s.id, "span is missing start_tick or end_tick")
            )
            continue
        if s.start_tick < 0:
            violations.append(
                Violation("negative_tick", s.id, f"start_tick={s.start_tick} < 0")
            )
        expected_end = s.start_tick + lengths[s.id] - 1
        if s.end_tick != expected_end:
            violations.append(
                Violation(
                    "length_mismatch",
                    s.id,
                    f"end_tick={s.end_tick} != start_tick({s.start_tick}) + len({lengths[s.id]}) - 1 ({expected_end})",
                )
            )

    if any(v.code == "unscheduled" for v in violations):
        return CausalityReport(ok=False, violations=violations)

    # 2. Check channel non-overlap (each channel can emit at most 1 token per tick).
    by_channel: dict[str, list[Span]] = defaultdict(list)
    for s in episode.spans:
        by_channel[s.channel].append(s)
    for ch, spans in by_channel.items():
        spans_sorted = sorted(spans, key=lambda x: (x.start_tick, x.end_tick))
        for prev, curr in zip(spans_sorted, spans_sorted[1:]):
            assert prev.end_tick is not None and curr.start_tick is not None
            if curr.start_tick <= prev.end_tick:
                violations.append(
                    Violation(
                        "channel_overlap",
                        curr.id,
                        f"channel {ch} overlap: {prev.id}[{prev.start_tick}..{prev.end_tick}] vs {curr.id}[{curr.start_tick}..{curr.end_tick}]",
                    )
                )

    # 3. Check explicit dependency edges.
    for s in episode.spans:
        assert s.start_tick is not None
        for dep in s.depends_on:
            if dep.span_id not in by_id:
                violations.append(
                    Violation("missing_dep", s.id, f"depends on unknown span {dep.span_id!r}")
                )
                continue
            if dep.span_id == s.id:
                violations.append(Violation("self_dep", s.id, "span depends on itself"))
                continue
            src = by_id[dep.span_id]
            req = _required_start_tick(
                dep,
                src,
                lengths[src.id],
                target=s,
                allow_eom_overlap=allow_eom_overlap,
            )
            if s.start_tick < req:
                violations.append(
                    Violation(
                        "causal_violation",
                        s.id,
                        f"{s.id} starts at tick {s.start_tick}, but {dep.mode}({src.id}[{src.start_tick}..{src.end_tick}]) requires >= {req}",
                    )
                )

    # 4. Check tool_result -> tool_call causal integrity by call_id.
    call_id_to_span: dict[str, Span] = {}
    for s in episode.spans:
        if s.kind == "tool_call" and isinstance(s.content, dict) and s.content.get("call_id"):
            call_id_to_span[str(s.content["call_id"])] = s
    for s in episode.spans:
        if s.kind == "tool_result" and isinstance(s.content, dict) and s.content.get("call_id"):
            cid = str(s.content["call_id"])
            call_span = call_id_to_span.get(cid)
            if call_span is not None:
                assert s.start_tick is not None and call_span.end_tick is not None
                if s.start_tick < call_span.end_tick + 1:
                    violations.append(
                        Violation(
                            "tool_result_before_call",
                            s.id,
                            f"tool_result {s.id} (call_id={cid}) starts at {s.start_tick} before tool_call {call_span.id} ends at {call_span.end_tick}",
                        )
                    )

    # 5. Check no output span starts before the first input token has arrived (+1 tick).
    input_starts = [s.start_tick for s in episode.spans if s.is_input and s.start_tick is not None]
    if input_starts:
        first_in = min(input_starts)
        for s in episode.spans:
            if s.is_output and s.start_tick is not None and s.start_tick <= first_in:
                violations.append(
                    Violation(
                        "output_before_input",
                        s.id,
                        f"output {s.id} starts at tick {s.start_tick} <= first input tick {first_in}",
                    )
                )

    stats = compute_parallelism_stats(episode)
    return CausalityReport(ok=len(violations) == 0, violations=violations, stats=stats)


def compute_parallelism_stats(episode: Episode) -> ParallelismStats:
    if not episode.spans:
        return ParallelismStats()
    max_tick = max((s.end_tick for s in episode.spans if s.end_tick is not None), default=-1)
    if max_tick < 0:
        return ParallelismStats()
    total_ticks = max_tick + 1

    active_by_tick: list[set[str]] = [set() for _ in range(total_ticks)]
    output_tokens = 0
    for s in episode.spans:
        if s.start_tick is None or s.end_tick is None:
            continue
        for t in range(s.start_tick, s.end_tick + 1):
            active_by_tick[t].add(s.channel)
            if s.is_output:
                output_tokens += 1

    active_out = 0
    multi_out = 0
    talk_work = 0
    think_talk = 0
    par_tool = 0
    out_set = set(OUTPUT_CHANNELS)
    for chs in active_by_tick:
        outs = chs & out_set
        if outs:
            active_out += 1
        if len(outs) >= 2:
            multi_out += 1
        if "user_output" in chs and (
            "tool_calls" in chs
            or "tool_input" in chs
            or "agent_msg_output" in chs
            or "agent_msg_input" in chs
        ):
            talk_work += 1
        if "thinking" in chs and "user_output" in chs:
            think_talk += 1
        if "tool_calls" in chs and ("tool_input" in chs or "agent_msg_output" in chs):
            par_tool += 1

    return ParallelismStats(
        total_ticks=total_ticks,
        active_output_ticks=active_out,
        multi_output_ticks=multi_out,
        talk_while_work_ticks=talk_work,
        think_while_talk_ticks=think_talk,
        parallel_tool_ticks=par_tool,
        output_density=output_tokens / max(1, 4 * total_ticks),
    )


def schedule_asap(
    episode: Episode,
    token_lengths: Mapping[str, int] | None = None,
    *,
    tool_latency: int = 2,
    peer_latency: int = 3,
    channel_gap: int = 0,
    allow_eom_overlap: bool = True,
) -> Episode:
    """Programmatic ASAP topological scheduler.

    Packs every span as early as causality and per-channel exclusivity allow,
    automatically compressing dead sequential gaps so that:
    - independent ``thinking``, ``user_output``, ``tool_calls``, and
      ``agent_msg_output`` spans run concurrently;
    - ``tool_result`` arrives ``tool_latency`` ticks after its ``tool_call``;
    - ``agent_msg_input`` replies arrive ``peer_latency`` ticks after their
      triggering ``agent_msg_output``.
    """
    by_id = episode.span_map()
    order_index = {s.id: idx for idx, s in enumerate(episode.spans)}
    lengths = {
        s.id: (
            int(token_lengths[s.id])
            if token_lengths is not None and s.id in token_lengths
            else estimate_token_length(s)
        )
        for s in episode.spans
    }

    # Build topological order respecting both explicit dependencies and
    # original declaration order within the same channel.
    indeg: dict[str, int] = {s.id: 0 for s in episode.spans}
    adj: dict[str, list[str]] = defaultdict(list)

    # Implicit same-channel serialization in declaration order.
    last_on_ch: dict[str, str] = {}
    same_ch_prev: dict[str, str] = {}
    for s in episode.spans:
        if s.channel in last_on_ch:
            prev_id = last_on_ch[s.channel]
            same_ch_prev[s.id] = prev_id
            adj[prev_id].append(s.id)
            indeg[s.id] += 1
        last_on_ch[s.channel] = s.id

    for s in episode.spans:
        for dep in s.depends_on:
            if dep.span_id not in by_id:
                raise ValueError(f"span {s.id} depends on unknown span {dep.span_id!r}")
            adj[dep.span_id].append(s.id)
            indeg[s.id] += 1

    # Kahn's algorithm with stable original-order priority.
    ready = sorted([sid for sid, d in indeg.items() if d == 0], key=lambda x: order_index[x])
    q: deque[str] = deque(ready)
    topo: list[str] = []
    while q:
        u = q.popleft()
        topo.append(u)
        newly_ready = []
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                newly_ready.append(v)
        for v in sorted(newly_ready, key=lambda x: order_index[x]):
            q.append(v)

    if len(topo) != len(episode.spans):
        raise ValueError(f"episode {episode.id}: cyclic dependency graph detected")

    # Schedule each span as early as allowed.
    channel_free_at: dict[str, int] = {ch: 0 for ch in CHANNELS}
    first_input_start: int | None = None

    for sid in topo:
        s = by_id[sid]
        earliest = channel_free_at[s.channel]
        for dep in s.depends_on:
            src = by_id[dep.span_id]
            req = _required_start_tick(
                dep,
                src,
                lengths[src.id],
                target=s,
                allow_eom_overlap=allow_eom_overlap,
            )
            # Add realistic latency for tool_result / peer reply if no explicit offset.
            if dep.mode == "after_end" and dep.offset == 0:
                if s.kind == "tool_result" and src.kind == "tool_call":
                    req = src.end_tick + 1 + tool_latency
                elif s.channel == "agent_msg_input" and src.channel == "agent_msg_output":
                    req = src.end_tick + 1 + peer_latency
            if req > earliest:
                earliest = req
        if s.is_output and first_input_start is not None:
            earliest = max(earliest, first_input_start + 1)

        s.start_tick = earliest
        s.end_tick = earliest + lengths[s.id] - 1
        channel_free_at[s.channel] = s.end_tick + 1 + channel_gap
        if s.is_input and (first_input_start is None or s.start_tick < first_input_start):
            first_input_start = s.start_tick

    report = verify_causality(episode, lengths, allow_eom_overlap=allow_eom_overlap)
    episode.causality_verified = report.ok
    if not report.ok:
        msgs = "; ".join(f"{v.code}({v.span_id}): {v.message}" for v in report.violations[:5])
        raise ValueError(f"schedule_asap failed causality verification on {episode.id}: {msgs}")
    return episode

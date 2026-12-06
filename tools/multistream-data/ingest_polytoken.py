#!/usr/bin/env python3
"""Mine local Polytoken session logs into model-agnostic 7-channel IR episodes.

Preserves FULL, untruncated tool outputs and exact causal dependency edges:
- user -> user_input
- assistant.thinking (when plaintext) -> thinking
- assistant.text -> user_output
- assistant.tool_use -> tool_calls (parallel calls in one assistant turn share
  the same causal prerequisites, so the ASAP scheduler packs them tightly!)
- tool_result -> tool_input (depends_on matching tool_call by call_id)
- subagent_spawn_v1 -> agent_msg_output
- subagent_complete / notification -> agent_msg_input (depends_on matching spawn)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from causality import schedule_asap
from schema import Dependency, Episode, Span, write_episodes_jsonl
from scrub import scrub_text, scrub_value

DEFAULT_SESSIONS_DIR = Path("/home/orual/.local/share/polytoken/sessions")


def _extract_tool_result_text(item: dict[str, Any]) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        if "text" in content and isinstance(content["text"], str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    if isinstance(content, list):
        parts = []
        for elem in content:
            if isinstance(elem, dict) and isinstance(elem.get("text"), str):
                parts.append(elem["text"])
            else:
                parts.append(json.dumps(elem, ensure_ascii=False))
        return "\n".join(parts)
    return "" if content is None else str(content)


def _extract_user_text(obj: dict[str, Any]) -> str:
    content = obj.get("content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict) and isinstance(b.get("text"), str):
                parts.append(b["text"])
            elif isinstance(b, str):
                parts.append(b)
        return "\n".join(parts)
    return str(content)


def parse_polytoken_session(
    log_path: Path,
    *,
    turns_per_episode: int = 2,
    min_spans: int = 3,
    scrub: bool = True,
) -> list[Episode]:
    """Parse one Polytoken log.jsonl into causal IR episodes (untruncated)."""
    session_id = log_path.parent.name
    events: list[dict[str, Any]] = []
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            etype = obj.get("type")
            if etype in (
                "user",
                "assistant",
                "tool_result",
                "subagent_spawn",
                "subagent_spawn_v1",
                "subagent_complete",
                "notification",
                "compaction_fencepost",
            ):
                events.append(obj)

    if not events:
        return []

    # Segment session on human user turns (and compaction boundaries) into
    # clean multi-turn episodes.
    segments: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    user_count = 0

    for ev in events:
        etype = ev.get("type")
        if etype == "compaction_fencepost":
            if current:
                segments.append(current)
                current = []
                user_count = 0
            continue
        if etype == "user":
            if user_count >= turns_per_episode and current:
                segments.append(current)
                current = []
                user_count = 0
            user_count += 1
        if user_count > 0:
            current.append(ev)

    if current:
        segments.append(current)

    episodes: list[Episode] = []
    for seg_idx, seg in enumerate(segments):
        ep = _segment_to_episode(session_id, seg_idx, seg, scrub=scrub)
        if ep is not None and len(ep.spans) >= min_spans:
            episodes.append(ep)
    return episodes


def _segment_to_episode(
    session_id: str,
    seg_idx: int,
    seg: list[dict[str, Any]],
    *,
    scrub: bool,
) -> Episode | None:
    spans: list[Span] = []
    span_counter = 0

    def next_id(prefix: str) -> str:
        nonlocal span_counter
        sid = f"{prefix}{span_counter}"
        span_counter += 1
        return sid

    def clean_str(s: str) -> str:
        return scrub_text(s) if scrub else s

    def clean_val(v: Any) -> Any:
        return scrub_value(v) if scrub else v

    # Track causal anchors for events within this segment.
    last_input_ids: list[str] = []
    last_assistant_out_ids: list[str] = []
    call_id_to_span_id: dict[str, str] = {}
    call_id_to_tool_name: dict[str, str] = {}
    call_id_is_peer: dict[str, str] = {}  # call_id -> peer name
    pending_peer_spawns: list[str] = []  # recent `subagent` tool_use span IDs
    handle_to_spawn_id: dict[str, str] = {}

    has_plaintext_thinking = False
    has_opaque_reasoning = False
    has_subagents = False
    num_tool_calls = 0
    num_peer_msgs = 0
    num_user_turns = 0

    for ev in seg:
        etype = ev.get("type")

        if etype == "user":
            text = clean_str(_extract_user_text(ev)).strip()
            if not text:
                continue
            sid = next_id("u")
            deps = [Dependency(x) for x in last_assistant_out_ids]
            spans.append(
                Span(
                    id=sid,
                    channel="user_input",
                    kind="text",
                    content=text,
                    eom=True,
                    depends_on=deps,
                )
            )
            last_input_ids = [sid]
            num_user_turns += 1

        elif etype == "assistant":
            if not last_input_ids:
                # Never emit assistant output before the first non-empty input!
                continue
            blocks = ev.get("blocks") or []
            if not blocks:
                continue
            prereqs = [Dependency(x) for x in last_input_ids]
            turn_thinking_ids: list[str] = []
            turn_out_ids: list[str] = []

            for b in blocks:
                btype = b.get("type")
                if btype == "thinking":
                    txt = clean_str(str(b.get("text") or "")).strip()
                    if txt:
                        has_plaintext_thinking = True
                        sid = next_id("th")
                        spans.append(
                            Span(
                                id=sid,
                                channel="thinking",
                                kind="thinking",
                                content=txt,
                                eom=True,
                                depends_on=list(prereqs),
                            )
                        )
                        turn_thinking_ids.append(sid)
                        turn_out_ids.append(sid)
                    else:
                        has_opaque_reasoning = True

                elif btype == "open_ai_reasoning_opaque":
                    has_opaque_reasoning = True

                elif btype == "text":
                    txt = clean_str(str(b.get("text") or "")).strip()
                    if not txt:
                        continue
                    sid = next_id("uo")
                    # Allow user_output to start in parallel with thinking
                    # (depends on the same input prereqs, not blocked on thinking end!).
                    spans.append(
                        Span(
                            id=sid,
                            channel="user_output",
                            kind="text",
                            content=txt,
                            eom=True,
                            depends_on=list(prereqs),
                        )
                    )
                    turn_out_ids.append(sid)

                elif btype == "tool_use":
                    name = str(b.get("name") or "tool")
                    call_id = str(b.get("id") or b.get("tool_use_id") or next_id("call"))
                    args = clean_val(b.get("input", b.get("arguments", {})))
                    if name in ("subagent", "message_subagent") and isinstance(args, dict):
                        has_subagents = True
                        num_peer_msgs += 1
                        if name == "message_subagent":
                            peer = str(args.get("job_id") or args.get("handle") or "subagent")
                            body = str(args.get("message") or json.dumps(args, ensure_ascii=False))
                            tag = "peer_message"
                        else:
                            peer = str(args.get("handle") or args.get("subagent_type") or "subagent")
                            body = str(args.get("prompt") or json.dumps(args, ensure_ascii=False))
                            tag = "peer_handoff"
                        sid = next_id("po")
                        spans.append(
                            Span(
                                id=sid,
                                channel="agent_msg_output",
                                kind="peer_msg",
                                content={"peer": peer, "text": body},
                                eom=True,
                                depends_on=list(prereqs),
                                tags=[tag],
                            )
                        )
                        call_id_to_span_id[call_id] = sid
                        call_id_to_tool_name[call_id] = peer
                        call_id_is_peer[call_id] = peer
                        if name == "subagent":
                            pending_peer_spawns.append(sid)
                        else:
                            handle_to_spawn_id[peer] = sid
                        turn_out_ids.append(sid)
                    else:
                        sid = next_id("tc")
                        # Tool calls can fire as soon as input arrives (overlapping with
                        # user_output & thinking — "talking while working").
                        spans.append(
                            Span(
                                id=sid,
                                channel="tool_calls",
                                kind="tool_call",
                                content={"name": name, "arguments": args, "call_id": call_id},
                                eom=True,
                                depends_on=list(prereqs),
                            )
                        )
                        call_id_to_span_id[call_id] = sid
                        call_id_to_tool_name[call_id] = name
                        turn_out_ids.append(sid)
                        num_tool_calls += 1

            if turn_out_ids:
                last_assistant_out_ids = turn_out_ids

        elif etype == "tool_result":
            results = ev.get("results") or []
            new_inputs: list[str] = []
            for r in results:
                call_id = str(r.get("tool_use_id") or r.get("call_id") or "")
                # Skip orphan tool_results from before this segment's window.
                if call_id and call_id not in call_id_to_span_id:
                    continue
                content = clean_str(_extract_tool_result_text(r))
                is_error = bool(r.get("is_error", False))
                tool_name = call_id_to_tool_name.get(call_id, "tool")
                deps = (
                    [Dependency(call_id_to_span_id[call_id])]
                    if call_id in call_id_to_span_id
                    else [Dependency(x) for x in last_assistant_out_ids]
                )
                if call_id in call_id_is_peer:
                    peer = call_id_is_peer[call_id]
                    sid = next_id("pi")
                    spans.append(
                        Span(
                            id=sid,
                            channel="agent_msg_input",
                            kind="peer_msg",
                            content={"peer": peer, "text": content},
                            eom=True,
                            depends_on=deps,
                            tags=["peer_ack"],
                        )
                    )
                else:
                    sid = next_id("tr")
                    spans.append(
                        Span(
                            id=sid,
                            channel="tool_input",
                            kind="tool_result",
                            content={
                                "name": tool_name,
                                "call_id": call_id or None,
                                "content": content,
                                "is_error": is_error,
                            },
                            eom=True,
                            depends_on=deps,
                        )
                    )
                new_inputs.append(sid)
            if new_inputs:
                last_input_ids = new_inputs

        elif etype in ("subagent_spawn", "subagent_spawn_v1"):
            has_subagents = True
            handle = str(ev.get("handle") or "subagent")
            if pending_peer_spawns:
                # Link handle to the `subagent` tool_use already emitted on agent_msg_output.
                handle_to_spawn_id[handle] = pending_peer_spawns.pop(0)
            elif last_input_ids:
                stype = str(ev.get("subagent_type") or "worker")
                prompt = clean_str(
                    str(ev.get("prompt") or ev.get("task") or f"Spawn {stype} ({handle})")
                )
                sid = next_id("po")
                deps = [Dependency(x) for x in last_input_ids]
                spans.append(
                    Span(
                        id=sid,
                        channel="agent_msg_output",
                        kind="peer_msg",
                        content={"peer": handle, "text": prompt},
                        eom=True,
                        depends_on=deps,
                        tags=["peer_handoff"],
                    )
                )
                handle_to_spawn_id[handle] = sid
                last_assistant_out_ids.append(sid)

        elif etype == "subagent_complete":
            handle = str(ev.get("handle") or "subagent")
            if handle not in handle_to_spawn_id:
                continue
            has_subagents = True
            summary = clean_str(str(ev.get("result_summary") or ""))
            if not summary:
                summary = json.dumps(clean_val(ev.get("outcome", {})), ensure_ascii=False)
            sid = next_id("pi")
            spans.append(
                Span(
                    id=sid,
                    channel="agent_msg_input",
                    kind="peer_msg",
                    content={"peer": handle, "text": summary},
                    eom=True,
                    depends_on=[Dependency(handle_to_spawn_id[handle])],
                    tags=["peer_reply"],
                )
            )
            last_input_ids = [sid]

        elif etype == "notification":
            notifs = ev.get("notifications") or []
            new_inputs = []
            for n in notifs:
                txt = clean_str(json.dumps(n, ensure_ascii=False))
                sid = next_id("pi")
                deps = [Dependency(x) for x in last_assistant_out_ids]
                spans.append(
                    Span(
                        id=sid,
                        channel="agent_msg_input",
                        kind="peer_msg",
                        content={"peer": "system_job", "text": txt},
                        eom=True,
                        depends_on=deps,
                        tags=["async_notification"],
                    )
                )
                new_inputs.append(sid)
            if new_inputs:
                last_input_ids = new_inputs

    # Must have at least one user_input and one output span.
    if not any(s.is_input for s in spans) or not any(s.is_output for s in spans):
        return None

    ep = Episode(
        id=f"polytoken:{session_id}:seg{seg_idx:04d}",
        source="polytoken",
        spans=spans,
        source_meta={
            "session_id": session_id,
            "segment": seg_idx,
            "num_user_turns": num_user_turns,
            "num_tool_calls": num_tool_calls,
            "num_peer_msgs": num_peer_msgs,
            "has_plaintext_thinking": has_plaintext_thinking,
            "has_opaque_reasoning": has_opaque_reasoning,
            "has_subagents": has_subagents,
        },
    )
    schedule_asap(ep)
    return ep


def main() -> None:
    ap = argparse.ArgumentParser(description="Mine Polytoken logs into 7-channel IR JSONL")
    ap.add_argument("--sessions-dir", type=Path, default=DEFAULT_SESSIONS_DIR)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--turns-per-episode", type=int, default=2)
    ap.add_argument("--max-episodes", type=int, default=0, help="0 = unlimited")
    ap.add_argument(
        "--only-plaintext-thinking",
        action="store_true",
        help="Keep only episodes that already have plaintext thinking blocks",
    )
    ap.add_argument("--no-scrub", action="store_true")
    args = ap.parse_args()

    episodes: list[Episode] = []
    log_files = sorted(args.sessions_dir.glob("*/log.jsonl"))
    for lp in log_files:
        for ep in parse_polytoken_session(
            lp,
            turns_per_episode=args.turns_per_episode,
            scrub=not args.no_scrub,
        ):
            if args.only_plaintext_thinking and not ep.source_meta["has_plaintext_thinking"]:
                continue
            episodes.append(ep)
            if args.max_episodes and len(episodes) >= args.max_episodes:
                break
        if args.max_episodes and len(episodes) >= args.max_episodes:
            break

    n = write_episodes_jsonl(args.out, episodes)
    n_think = sum(1 for e in episodes if e.source_meta["has_plaintext_thinking"])
    n_sub = sum(1 for e in episodes if e.source_meta["has_subagents"])
    n_tools = sum(e.source_meta["num_tool_calls"] for e in episodes)
    n_peers = sum(e.source_meta["num_peer_msgs"] for e in episodes)
    print(
        f"Wrote {n} Polytoken IR episodes to {args.out} "
        f"(plaintext_thinking={n_think}, subagent_episodes={n_sub}, "
        f"tool_calls={n_tools}, peer_msgs={n_peers})"
    )


if __name__ == "__main__":
    main()

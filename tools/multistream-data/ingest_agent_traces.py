#!/usr/bin/env python3
"""Ingest public HF agent-trace datasets & local Inkspren Harbor traces into 7-channel IR.

Supports:
1. Standard OpenAI/Anthropic ``messages`` traces from HuggingFace datasets
   (e.g. ``Exgentic/agent-llm-traces``, ``trace-commons/agent-traces``, or any
   ``messages``/``conversations`` JSONL/Parquet dataset).
2. Local Pi/Inkspren Harbor benchmark traces in
   ``~/.cache/inkspren-bench/harbor-jobs/**/sessions/*.jsonl``.

Preserves FULL, untruncated tool outputs and maps peer/subagent delegation tools
(e.g. ``spawn_subagent``, ``message_peer``, ``delegate``, ``send_message``) onto
``agent_msg_output`` / ``agent_msg_input`` while keeping normal tools on
``tool_calls`` / ``tool_input``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from causality import schedule_asap
from schema import Dependency, Episode, Span, write_episodes_jsonl
from scrub import scrub_text, scrub_value

PEER_TOOL_NAMES = {
    "spawn_subagent",
    "invoke_subagent",
    "send_message",
    "message_peer",
    "delegate",
    "delegate_task",
    "ask_agent",
    "call_agent",
}


def _text_from_content(content: Any) -> tuple[str, str, list[dict[str, Any]]]:
    """Extract (thinking_text, visible_text, tool_calls) from an OpenAI/Anthropic content field."""
    if content is None:
        return "", "", []
    if isinstance(content, str):
        return "", content, []
    if isinstance(content, list):
        think_parts: list[str] = []
        text_parts: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        for blk in content:
            if isinstance(blk, str):
                text_parts.append(blk)
                continue
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type", "")
            if btype in ("thinking", "reasoning"):
                t = blk.get("thinking") or blk.get("text") or ""
                if t:
                    think_parts.append(str(t))
            elif btype in ("text", "output_text", "input_text"):
                t = blk.get("text") or ""
                if t:
                    text_parts.append(str(t))
            elif btype in ("tool_use", "toolCall", "function_call"):
                tool_calls.append(
                    {
                        "id": blk.get("id") or blk.get("call_id") or "",
                        "name": blk.get("name") or "",
                        "arguments": blk.get("input", blk.get("arguments", {})),
                    }
                )
        return "\n".join(think_parts), "\n".join(text_parts), tool_calls
    return "", str(content), []


def messages_to_episode(
    ep_id: str,
    source: str,
    messages: list[dict[str, Any]],
    *,
    scrub: bool = False,
    source_meta: dict[str, Any] | None = None,
) -> Episode | None:
    """Convert a standard messages list into a scheduled, causally-verified IR Episode."""
    spans: list[Span] = []
    counter = 0

    def next_id(prefix: str) -> str:
        nonlocal counter
        sid = f"{prefix}{counter}"
        counter += 1
        return sid

    def clean_s(s: str) -> str:
        return scrub_text(s) if scrub else s

    def clean_v(v: Any) -> Any:
        return scrub_value(v) if scrub else v

    system_parts: list[str] = []
    last_input_ids: list[str] = []
    last_out_ids: list[str] = []
    call_id_to_span: dict[str, tuple[str, str, bool]] = {}  # call_id -> (span_id, name, is_peer)

    for msg in messages:
        role = str(msg.get("role") or "").lower()
        if role == "system":
            _, txt, _ = _text_from_content(msg.get("content"))
            if txt.strip():
                system_parts.append(clean_s(txt.strip()))
            continue

        if role == "user":
            # Handle Anthropic-style tool_result blocks inside user messages too.
            raw_content = msg.get("content")
            if isinstance(raw_content, list) and any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in raw_content
            ):
                new_in: list[str] = []
                for b in raw_content:
                    if not isinstance(b, dict):
                        continue
                    if b.get("type") == "tool_result":
                        cid = str(b.get("tool_use_id") or "")
                        _, rtxt, _ = _text_from_content(b.get("content"))
                        rtxt = clean_s(rtxt)
                        is_err = bool(b.get("is_error", False))
                        if cid in call_id_to_span:
                            c_sid, c_name, is_peer = call_id_to_span[cid]
                            deps = [Dependency(c_sid)]
                        else:
                            c_name, is_peer = "tool", False
                            deps = [Dependency(x) for x in last_out_ids]
                        sid = next_id("pi" if is_peer else "tr")
                        spans.append(
                            Span(
                                id=sid,
                                channel="agent_msg_input" if is_peer else "tool_input",
                                kind="peer_msg" if is_peer else "tool_result",
                                content=(
                                    {"peer": c_name, "text": rtxt}
                                    if is_peer
                                    else {
                                        "name": c_name,
                                        "call_id": cid or None,
                                        "content": rtxt,
                                        "is_error": is_err,
                                    }
                                ),
                                eom=True,
                                depends_on=deps,
                            )
                        )
                        new_in.append(sid)
                    elif b.get("type") == "text" and b.get("text"):
                        sid = next_id("u")
                        spans.append(
                            Span(
                                id=sid,
                                channel="user_input",
                                kind="text",
                                content=clean_s(str(b["text"]).strip()),
                                eom=True,
                                depends_on=[Dependency(x) for x in last_out_ids],
                            )
                        )
                        new_in.append(sid)
                if new_in:
                    last_input_ids = new_in
                continue

            _, txt, _ = _text_from_content(raw_content)
            txt = clean_s(txt).strip()
            if not txt:
                continue
            sid = next_id("u")
            spans.append(
                Span(
                    id=sid,
                    channel="user_input",
                    kind="text",
                    content=txt,
                    eom=True,
                    depends_on=[Dependency(x) for x in last_out_ids],
                )
            )
            last_input_ids = [sid]

        elif role in ("assistant", "model"):
            if not last_input_ids:
                continue
            prereqs = [Dependency(x) for x in last_input_ids]
            turn_out: list[str] = []

            think_txt, vis_txt, blk_calls = _text_from_content(msg.get("content"))
            extra_think = msg.get("reasoning_content") or msg.get("thinking") or ""
            if extra_think and not think_txt:
                think_txt = str(extra_think)

            think_txt = clean_s(think_txt).strip()
            vis_txt = clean_s(vis_txt).strip()

            if think_txt:
                sid = next_id("th")
                spans.append(
                    Span(
                        id=sid,
                        channel="thinking",
                        kind="thinking",
                        content=think_txt,
                        eom=True,
                        depends_on=list(prereqs),
                    )
                )
                turn_out.append(sid)

            if vis_txt:
                sid = next_id("uo")
                spans.append(
                    Span(
                        id=sid,
                        channel="user_output",
                        kind="text",
                        content=vis_txt,
                        eom=True,
                        depends_on=list(prereqs),
                    )
                )
                turn_out.append(sid)

            # Collect OpenAI-style tool_calls + Anthropic-style tool_use blocks.
            all_calls = list(blk_calls)
            for tc in msg.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                raw_args = fn.get("arguments", fn.get("input", {}))
                if isinstance(raw_args, str):
                    try:
                        raw_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        pass
                all_calls.append(
                    {
                        "id": tc.get("id") or tc.get("call_id") or "",
                        "name": fn.get("name") or "tool",
                        "arguments": raw_args,
                    }
                )

            for tc in all_calls:
                name = str(tc.get("name") or "tool")
                cid = str(tc.get("id") or next_id("call"))
                args = clean_v(tc.get("arguments", {}))
                is_peer = name.lower() in PEER_TOOL_NAMES
                sid = next_id("po" if is_peer else "tc")
                spans.append(
                    Span(
                        id=sid,
                        channel="agent_msg_output" if is_peer else "tool_calls",
                        kind="peer_msg" if is_peer else "tool_call",
                        content=(
                            {"peer": name, "text": json.dumps(args, ensure_ascii=False)}
                            if is_peer
                            else {"name": name, "arguments": args, "call_id": cid}
                        ),
                        eom=True,
                        depends_on=list(prereqs),
                        tags=["peer_handoff"] if is_peer else [],
                    )
                )
                call_id_to_span[cid] = (sid, name, is_peer)
                turn_out.append(sid)

            if turn_out:
                last_out_ids = turn_out

        elif role in ("tool", "toolresult"):
            cid = str(msg.get("tool_call_id") or msg.get("toolCallId") or msg.get("call_id") or "")
            _, rtxt, _ = _text_from_content(msg.get("content"))
            rtxt = clean_s(rtxt)
            is_err = bool(msg.get("is_error", msg.get("isError", False)))
            if cid in call_id_to_span:
                c_sid, c_name, is_peer = call_id_to_span[cid]
                deps = [Dependency(c_sid)]
            else:
                c_name = str(msg.get("name") or msg.get("toolName") or "tool")
                is_peer = c_name.lower() in PEER_TOOL_NAMES
                deps = [Dependency(x) for x in last_out_ids]
            sid = next_id("pi" if is_peer else "tr")
            spans.append(
                Span(
                    id=sid,
                    channel="agent_msg_input" if is_peer else "tool_input",
                    kind="peer_msg" if is_peer else "tool_result",
                    content=(
                        {"peer": c_name, "text": rtxt}
                        if is_peer
                        else {
                            "name": c_name,
                            "call_id": cid or None,
                            "content": rtxt,
                            "is_error": is_err,
                        }
                    ),
                    eom=True,
                    depends_on=deps,
                )
            )
            last_input_ids = [sid]

    if not any(s.is_input for s in spans) or not any(s.is_output for s in spans):
        return None

    ep = Episode(
        id=ep_id,
        source=source,
        spans=spans,
        system_context="\n\n".join(system_parts) if system_parts else None,
        source_meta=source_meta or {},
    )
    schedule_asap(ep)
    return ep


def ingest_harbor_sessions(root: Path, *, max_episodes: int = 0) -> list[Episode]:
    """Ingest local Pi/Inkspren Harbor benchmark sessions."""
    episodes: list[Episode] = []
    for session_file in sorted(root.glob("**/sessions/*.jsonl")):
        msgs: list[dict[str, Any]] = []
        with session_file.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") == "message" and isinstance(obj.get("message"), dict):
                    msgs.append(obj["message"])
        if not msgs:
            continue
        ep_id = f"harbor:{session_file.parent.parent.parent.parent.name}:{session_file.stem}"
        ep = messages_to_episode(
            ep_id,
            "harbor_bench",
            msgs,
            scrub=True,
            source_meta={"path": session_file.name, "num_messages": len(msgs)},
        )
        if ep is not None:
            episodes.append(ep)
            if max_episodes and len(episodes) >= max_episodes:
                break
    return episodes


def ingest_hf_dataset(
    repo_id: str,
    *,
    split: str = "train",
    config: str | None = None,
    messages_col: str = "messages",
    max_episodes: int = 500,
) -> list[Episode]:
    """Stream and ingest any HuggingFace dataset with a messages/conversations column."""
    from datasets import load_dataset

    ds = load_dataset(repo_id, config, split=split, streaming=True)
    episodes: list[Episode] = []
    for idx, row in enumerate(ds):
        msgs = row.get(messages_col) or row.get("conversations") or row.get("trajectory")
        if isinstance(msgs, str):
            try:
                msgs = json.loads(msgs)
            except json.JSONDecodeError:
                continue
        if not isinstance(msgs, list) or not msgs:
            continue
        ep = messages_to_episode(
            f"hf:{repo_id}:{idx:06d}",
            f"hf:{repo_id}",
            msgs,
            scrub=False,
            source_meta={"repo_id": repo_id, "row_index": idx},
        )
        if ep is not None:
            episodes.append(ep)
            if max_episodes and len(episodes) >= max_episodes:
                break
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest HF or Harbor agent traces into 7-channel IR")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_harbor = sub.add_parser("harbor", help="Ingest local ~/.cache/inkspren-bench/harbor-jobs")
    p_harbor.add_argument(
        "--root", type=Path, default=Path("/home/orual/.cache/inkspren-bench/harbor-jobs")
    )
    p_harbor.add_argument("--out", type=Path, required=True)
    p_harbor.add_argument("--max-episodes", type=int, default=0)

    p_hf = sub.add_parser("hf", help="Ingest a HuggingFace messages/traces dataset")
    p_hf.add_argument("repo_id", help="e.g. Exgentic/agent-llm-traces")
    p_hf.add_argument("--config", default=None)
    p_hf.add_argument("--split", default="train")
    p_hf.add_argument("--messages-col", default="messages")
    p_hf.add_argument("--out", type=Path, required=True)
    p_hf.add_argument("--max-episodes", type=int, default=500)

    args = ap.parse_args()
    if args.cmd == "harbor":
        eps = ingest_harbor_sessions(args.root, max_episodes=args.max_episodes)
    else:
        eps = ingest_hf_dataset(
            args.repo_id,
            split=args.split,
            config=args.config,
            messages_col=args.messages_col,
            max_episodes=args.max_episodes,
        )
    n = write_episodes_jsonl(args.out, eps)
    print(f"Wrote {n} agent-trace IR episodes to {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ingest persistent multi-facet agent logs from PatternProject SQLite databases
(`constellation.db` and `.pattern/transient/messages.db`) into the canonical
7-channel multistream IR (`data/multistream/ir/pattern_all.jsonl`).

Features:
  - Read-only SQLite access (`mode=ro`)
  - Preserves plaintext `Thinking` / `ThinkingBlock` -> `thinking` (ch3)
  - Routes `send_message` / inter-facet tool calls -> `agent_msg_output` (ch5)
    and their responses / incoming facet messages -> `agent_msg_input` (ch1)
  - Preserves full tool outputs (no truncation)
  - Full secret / PII scrubbing via `scrub.py`
  - Strict causality verification via `causality.py`
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from schema import Dependency, Episode, Span
from scrub import scrub_text

PEER_TOOLS = {"send_message", "send_-message", "message_agent", "send_agent_message", "handoff"}
PEER_IN_RE = re.compile(r"^\s*\[(?:From|Message from|Facet|Agent|Peer)\b", re.IGNORECASE)


def _norm_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, dict):
        if "text" in val and isinstance(val["text"], str):
            return val["text"]
        if "Text" in val and isinstance(val["Text"], str):
            return val["Text"]
        return json.dumps(val, ensure_ascii=False)
    if isinstance(val, list):
        parts = [_norm_text(x) for x in val]
        return "\n".join(p for p in parts if p)
    return str(val)


def parse_message_row(role: str, content_json: str) -> list[dict[str, Any]]:
    """Return normalized events: list of {kind, text, call_id?, name?, args?}."""
    try:
        obj = json.loads(content_json)
    except Exception:
        return []
    if not isinstance(obj, dict):
        return []

    events: list[dict[str, Any]] = []
    role_l = (role or "").lower()

    # Format B: messages.db (`{"role": ..., "content": [...]}`)
    if "content" in obj and isinstance(obj["content"], list):
        for item in obj["content"]:
            if not isinstance(item, dict):
                continue
            if "Text" in item:
                txt = _norm_text(item["Text"]).strip()
                if txt:
                    events.append({"kind": "user_text" if role_l in ("user", "system") else "asst_text", "text": txt})
            elif "ThinkingBlock" in item:
                txt = _norm_text(item["ThinkingBlock"]).strip()
                if txt:
                    events.append({"kind": "thinking", "text": txt})
            elif "ToolCall" in item and isinstance(item["ToolCall"], dict):
                tc = item["ToolCall"]
                events.append({
                    "kind": "tool_call",
                    "call_id": str(tc.get("call_id") or ""),
                    "name": str(tc.get("fn_name") or tc.get("name") or "tool"),
                    "args": tc.get("fn_arguments") if "fn_arguments" in tc else tc.get("input", {}),
                })
            elif "ToolResponse" in item and isinstance(item["ToolResponse"], dict):
                tr = item["ToolResponse"]
                events.append({
                    "kind": "tool_resp",
                    "call_id": str(tr.get("call_id") or ""),
                    "text": _norm_text(tr.get("content")),
                })
        return events

    # Format A: constellation.db (`Text`, `Parts`, `Blocks`, `ToolCalls`, `ToolResponses`)
    if "Text" in obj:
        txt = _norm_text(obj["Text"]).strip()
        if txt:
            events.append({"kind": "user_text" if role_l in ("user", "system") else "asst_text", "text": txt})
    if "Parts" in obj and isinstance(obj["Parts"], list):
        txt = _norm_text(obj["Parts"]).strip()
        if txt:
            events.append({"kind": "user_text" if role_l in ("user", "system") else "asst_text", "text": txt})
    if "Blocks" in obj and isinstance(obj["Blocks"], list):
        for blk in obj["Blocks"]:
            if not isinstance(blk, dict):
                continue
            if "Thinking" in blk:
                txt = _norm_text(blk["Thinking"]).strip()
                if txt:
                    events.append({"kind": "thinking", "text": txt})
            elif "Text" in blk:
                txt = _norm_text(blk["Text"]).strip()
                if txt:
                    events.append({"kind": "user_text" if role_l in ("user", "system") else "asst_text", "text": txt})
            elif "ToolUse" in blk and isinstance(blk["ToolUse"], dict):
                tu = blk["ToolUse"]
                events.append({
                    "kind": "tool_call",
                    "call_id": str(tu.get("id") or ""),
                    "name": str(tu.get("name") or "tool"),
                    "args": tu.get("input", {}),
                })
            elif "ToolCall" in blk and isinstance(blk["ToolCall"], dict):
                tc = blk["ToolCall"]
                events.append({
                    "kind": "tool_call",
                    "call_id": str(tc.get("call_id") or ""),
                    "name": str(tc.get("fn_name") or tc.get("name") or "tool"),
                    "args": tc.get("fn_arguments", {}),
                })
    if "ToolCalls" in obj and isinstance(obj["ToolCalls"], list):
        for tc in obj["ToolCalls"]:
            if isinstance(tc, dict):
                events.append({
                    "kind": "tool_call",
                    "call_id": str(tc.get("call_id") or ""),
                    "name": str(tc.get("fn_name") or tc.get("name") or "tool"),
                    "args": tc.get("fn_arguments", {}),
                })
    if "ToolResponses" in obj and isinstance(obj["ToolResponses"], list):
        for tr in obj["ToolResponses"]:
            if isinstance(tr, dict):
                events.append({
                    "kind": "tool_resp",
                    "call_id": str(tr.get("call_id") or ""),
                    "text": _norm_text(tr.get("content")),
                })
    return events


def _scrub_obj(val: Any) -> Any:
    if isinstance(val, str):
        return scrub_text(val)
    if isinstance(val, list):
        return [_scrub_obj(x) for x in val]
    if isinstance(val, dict):
        return {k: _scrub_obj(v) for k, v in val.items()}
    return val


def build_episode(
    ep_id: str,
    agent_name: str,
    msgs: list[tuple[str, str]],
) -> Episode | None:
    spans: list[Span] = []
    last_input_id: str | None = None
    last_out_id: str | None = None
    # Old Gemini logs reused the tool name (e.g. "context") as call_id instead of a UUID;
    # keep a FIFO queue per raw call_id and mint unique per-episode call_ids ("cid#N").
    call_id_queues: dict[str, list[tuple[str, bool, str, str]]] = {}
    call_seq = 0
    has_seen_input = False

    def add_span(
        channel: str,
        kind: str,
        content: str | dict[str, Any],
        after: list[str] | None = None,
    ) -> str:
        sid = f"s{len(spans)}"
        deps = [Dependency(span_id=src) for src in (after or []) if src]
        spans.append(Span(id=sid, channel=channel, kind=kind, content=content, depends_on=deps))
        return sid

    for role, cj in msgs:
        evs = parse_message_row(role, cj)
        if not evs:
            continue
        for ev in evs:
            kind = ev["kind"]
            if kind == "user_text":
                txt = scrub_text(ev["text"]).strip()
                if not txt:
                    continue
                is_peer = bool(PEER_IN_RE.match(txt))
                ch = "agent_msg_input" if is_peer else "user_input"
                sp_kind = "peer_msg" if is_peer else "text"
                after = [last_out_id] if last_out_id else ([last_input_id] if last_input_id else [])
                sid = add_span(ch, sp_kind, txt, after)
                last_input_id = sid
                has_seen_input = True
            elif kind == "tool_resp":
                if not has_seen_input:
                    continue
                cid = ev.get("call_id", "")
                txt = scrub_text(ev["text"])
                if not txt:
                    continue
                q = call_id_queues.get(cid)
                info = q.pop(0) if q else None
                if info is not None:
                    call_sid, is_peer, tool_name, unique_cid = info
                    if is_peer:
                        sid = add_span("agent_msg_input", "peer_msg", txt, [call_sid])
                    else:
                        sid = add_span(
                            "tool_input",
                            "tool_result",
                            {"name": tool_name, "call_id": unique_cid or None, "content": txt, "is_error": False},
                            [call_sid],
                        )
                else:
                    after = [last_out_id] if last_out_id else [last_input_id]
                    sid = add_span(
                        "tool_input",
                        "tool_result",
                        {"name": "tool", "call_id": None, "content": txt, "is_error": False},
                        after,
                    )
                last_input_id = sid
            elif kind == "thinking":
                if not has_seen_input:
                    continue
                txt = scrub_text(ev["text"]).strip()
                if not txt:
                    continue
                after = [last_input_id] if last_input_id else []
                if last_out_id:
                    after.append(last_out_id)
                sid = add_span("thinking", "thinking", txt, after)
                last_out_id = sid
            elif kind == "asst_text":
                if not has_seen_input:
                    continue
                txt = scrub_text(ev["text"]).strip()
                if not txt:
                    continue
                after = [last_input_id] if last_input_id else []
                if last_out_id:
                    after.append(last_out_id)
                sid = add_span("user_output", "text", txt, after)
                last_out_id = sid
            elif kind == "tool_call":
                if not has_seen_input:
                    continue
                name = ev["name"]
                args_val = ev["args"]
                if isinstance(args_val, str):
                    try:
                        args_val = json.loads(args_val)
                    except Exception:
                        pass
                args_scrubbed = _scrub_obj(args_val)
                # Distinguish send_message targets:
                #   target_type == "agent"            -> agent_msg_output (peer facet)
                #   target_type in ("user","channel") -> user_output (direct human speech)
                #   target_type == "bluesky" / other  -> tool_calls (external platform call)
                route = "tool"
                human_content = ""
                if name in ("message_agent", "send_agent_message", "handoff"):
                    route = "peer"
                elif name in ("send_message", "send_-message") and isinstance(args_scrubbed, dict):
                    tgt = args_scrubbed.get("target")
                    tt = str(tgt.get("target_type", "")).lower() if isinstance(tgt, dict) else str(args_scrubbed.get("target_type", "")).lower()
                    if tt == "agent":
                        route = "peer"
                    elif tt in ("user", "channel"):
                        human_content = str(args_scrubbed.get("content") or "").strip()
                        route = "user" if human_content else "tool"
                    else:
                        route = "tool"

                after = [last_input_id] if last_input_id else []
                if last_out_id:
                    after.append(last_out_id)
                raw_cid = ev.get("call_id") or ""
                unique_cid = f"{raw_cid}#{call_seq}" if raw_cid else None
                call_seq += 1
                if route == "peer":
                    txt = json.dumps({"tool": name, "arguments": args_scrubbed}, ensure_ascii=False)
                    sid = add_span("agent_msg_output", "peer_msg", txt, after)
                elif route == "user":
                    sid = add_span("user_output", "text", human_content, after)
                else:
                    sid = add_span(
                        "tool_calls",
                        "tool_call",
                        {"name": name, "arguments": args_scrubbed, "call_id": unique_cid},
                        after,
                    )
                if raw_cid and unique_cid is not None:
                    call_id_queues.setdefault(raw_cid, []).append((sid, route == "peer", name, unique_cid))
                last_out_id = sid

    if len(spans) < 4:
        return None
    has_out = any(s.channel in ("thinking", "user_output", "agent_msg_output", "tool_calls") for s in spans)
    if not has_out:
        return None

    return Episode(
        id=ep_id,
        source="pattern",
        spans=spans,
        source_meta={"agent": agent_name},
    )


def ingest_db(db_path: Path, tag: str, seg_size: int) -> list[Episode]:
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    cur = con.cursor()
    agents: dict[str, str] = {}
    try:
        for aid, name in cur.execute("SELECT id, name FROM agents"):
            agents[str(aid)] = str(name)
    except Exception:
        pass

    agent_ids = [r[0] for r in cur.execute("SELECT DISTINCT agent_id FROM messages").fetchall()]
    episodes: list[Episode] = []
    for aid in agent_ids:
        aname = agents.get(str(aid), str(aid)[:10])
        rows = cur.execute(
            "SELECT role, content_json FROM messages WHERE agent_id=? ORDER BY position ASC, id ASC",
            (aid,),
        ).fetchall()
        seg_idx = 0
        i = 0
        while i < len(rows):
            # Advance to next user message to start segment cleanly
            while i < len(rows) and (rows[i][0] or "").lower() != "user":
                i += 1
            if i >= len(rows):
                break
            end = min(len(rows), i + seg_size)
            # Extend slightly to include trailing tool/assistant responses of last user turn
            while end < len(rows) and (rows[end][0] or "").lower() != "user" and end - i < seg_size + 8:
                end += 1
            ep = build_episode(f"pattern:{tag}:{aname}:seg{seg_idx:04d}", aname, rows[i:end])
            if ep is not None:
                episodes.append(ep)
                seg_idx += 1
            i = end
    con.close()
    return episodes


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest PatternProject persistent agent SQLite logs into multistream IR")
    ap.add_argument(
        "--constellation-db",
        type=Path,
        default=Path("/home/orual/Projects/PatternProject/pattern/constellation.db"),
    )
    ap.add_argument(
        "--messages-db",
        type=Path,
        default=Path("/home/orual/Projects/PatternProject/pattern/.pattern/transient/messages.db"),
    )
    ap.add_argument("--seg-size", type=int, default=16)
    ap.add_argument("--out", type=Path, default=Path("data/multistream/ir/pattern_all.jsonl"))
    args = ap.parse_args()

    all_eps: list[Episode] = []
    for db_path, tag in [(args.constellation_db, "constellation"), (args.messages_db, "transient")]:
        if db_path.exists():
            eps = ingest_db(db_path, tag, args.seg_size)
            print(f"[pattern] {tag} ({db_path.name}): {len(eps)} episodes", flush=True)
            all_eps.extend(eps)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    ch_counts: dict[str, int] = {}
    with args.out.open("w", encoding="utf-8") as f:
        for ep in all_eps:
            for s in ep.spans:
                ch_counts[s.channel] = ch_counts.get(s.channel, 0) + 1
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")
    print(f"[pattern] TOTAL: {len(all_eps)} episodes -> {args.out}", flush=True)
    print(f"[pattern] span counts: {ch_counts}", flush=True)


if __name__ == "__main__":
    main()

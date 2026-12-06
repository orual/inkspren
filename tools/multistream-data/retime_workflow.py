"""Dynamic run_workflow script: fan out subagents for fine-grained causal retiming.

Takes a batch of sequential or semi-parallel IR episodes (from Polytoken or HF
agent traces), asks lightweight ``flash`` subagents to split monolithic turns
into causally-valid multi-stream chunks:
  - early acknowledgments ("talking while working")
  - thinking-while-talking
  - speculative/incomplete-info thinking while a long user prompt is arriving
    (ONLY framed as predicting with incomplete info!)
  - concurrent progress updates while waiting on tool results or peer agents
  - synthesizing concise grounded thinking for turns that had opaque reasoning

Every subagent output is validated by ``schedule_asap`` + ``verify_causality``
before being written to ``out_path``; any causally invalid episode is rejected.

Run via run_workflow(
    ScriptPath="/home/orual/Projects/erisinky/tools/multistream-data/retime_workflow.py",
    Args={"in_path": "...", "out_path": "...", "limit": 12, "offset": 0},
    Description="Fine-grained causal retiming of multi-stream episodes"
)
"""

import json
import sys
from pathlib import Path

ROOT = Path(WORKSPACES[0])
sys.path.insert(0, str(ROOT / "tools/multistream-data"))

from causality import schedule_asap, verify_causality
from schema import Episode, read_episodes_jsonl, write_episodes_jsonl

in_path = Path(args.get("in_path", ROOT / "data/multistream/ir/polytoken_all.jsonl"))
out_path = Path(args.get("out_path", ROOT / "data/multistream/ir/polytoken_retimed.jsonl"))
limit = int(args.get("limit", 12))
offset = int(args.get("offset", 0))
max_raw_chars = int(args.get("max_raw_chars", 18000))
allow_chat = bool(args.get("allow_chat", False))
model_tier = str(args.get("model", "flash"))

SPAN_SCHEMA = {
    "type": "object",
    "required": ["spans"],
    "properties": {
        "spans": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["id", "channel", "kind", "content", "eom", "depends_on"],
                "properties": {
                    "id": {"type": "string"},
                    "channel": {
                        "type": "string",
                        "enum": [
                            "user_input",
                            "agent_msg_input",
                            "tool_input",
                            "thinking",
                            "user_output",
                            "agent_msg_output",
                            "tool_calls",
                        ],
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["text", "thinking", "tool_call", "tool_result", "peer_msg"],
                    },
                    "content": {},
                    "eom": {"type": "boolean"},
                    "depends_on": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["span_id"],
                            "properties": {
                                "span_id": {"type": "string"},
                                "mode": {
                                    "type": "string",
                                    "enum": ["after_end", "after_start", "after_fraction"],
                                },
                                "offset": {"type": "integer"},
                                "fraction": {"type": "number"},
                            },
                        },
                    },
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}

SYSTEM_INSTRUCTIONS = """You are a multi-stream causal retiming specialist for Inkspren's 7-channel LLM architecture.

Channels:
- Inputs (external, DO NOT invent fake facts or alter tool_result/user_input substance):
  - user_input (kind="text", content=str)
  - agent_msg_input (kind="peer_msg", content={"peer": str, "text": str})
  - tool_input (kind="tool_result", content={"name": str, "call_id": str|null, "content": str, "is_error": bool})
- Outputs (model-generated, can run in parallel across channels!):
  - thinking (kind="thinking", content=str)
  - user_output (kind="text", content=str)
  - agent_msg_output (kind="peer_msg", content={"peer": str, "text": str})
  - tool_calls (kind="tool_call", content={"name": str, "arguments": dict, "call_id": str})

HARD CAUSALITY RULES (violating these causes automatic rejection):
1. NEVER let the model think about, mention, or act on information from a user_input, tool_input, or agent_msg_input BEFORE that input span arrives!
   - If a span uses the full content of input X, set {"span_id": X, "mode": "after_end"}.
   - You MAY add an early speculative `thinking` chunk with {"span_id": u0, "mode": "after_fraction", "fraction": 0.4} ONLY if it is explicitly framed as tentative/predicting from the first part of the user's message and does NOT mention anything from the second half!
2. EVERY `tool_result` MUST have {"span_id": matching_tool_call_id, "mode": "after_end"} and MUST preserve the exact `call_id` and FULL untruncated tool output `content`!
3. EVERY `agent_msg_input` replying to a spawned peer MUST depend `after_end` on its `agent_msg_output`.
4. NEVER omit or truncate any `user_input`, `tool_calls`, `tool_input`, or `agent_msg_input` spans from the source episode.

YOUR GOAL — MAKE IT GENUINELY MULTI-STREAM:
- Split monolithic assistant turns into crisp streaming chunks (`eom: false` on intermediate chunks, `eom: true` on the final chunk of a turn):
  * Talk while working: emit a brief `user_output` acknowledgment (`eom: false`) concurrently with firing `tool_calls` or `agent_msg_output`!
  * Think while talking: overlap `thinking` chunks with `user_output` and `tool_calls`! NEVER put `user_output` or `tool_calls` as `mode: "after_end"` on `thinking` unless a multi-step derivation genuinely must finish first — instead, let `user_output`/`tool_calls` share the same input dependency (or use `{"span_id": th_id, "mode": "after_start", "offset": 2}`) so they run in parallel!
  * Parallel tools & peers: independent `tool_calls` and `agent_msg_output` share the same `depends_on` so they fire concurrently!
  * Grounded thinking synthesis: if a turn had no `thinking` span (opaque reasoning), write a concise, realistic `thinking` span strictly grounded ONLY in inputs that already arrived!
- Tag overlapping spans with descriptive tags: "talk_while_work", "think_while_talk", "early_ack", "speculative_think", "parallel_tools", "peer_handoff".

Return ONLY the JSON object {"spans": [...]} via the finish tool. Do NOT include start_tick or end_tick (the deterministic scheduler computes exact ticks)."""


phase("select_candidates")
all_eps = read_episodes_jsonl(in_path)
# Prefer episodes that have tool calls or subagents and fit cleanly in prompt context.
candidates = []
for ep in all_eps:
    raw_len = len(json.dumps(ep.to_dict(), ensure_ascii=False))
    has_work = allow_chat or any(
        s.channel in ("tool_calls", "agent_msg_output") for s in ep.spans
    )
    if has_work and raw_len <= max_raw_chars:
        candidates.append(ep)

batch = candidates[offset : offset + limit]
log(f"Selected {len(batch)} candidates (offset={offset}, total eligible={len(candidates)})")


def make_prompt(ep):
    # Strip precomputed ticks so the subagent focuses purely on causal DAG + chunking.
    clean_spans = []
    for s in ep.spans:
        d = s.to_dict()
        d.pop("start_tick", None)
        d.pop("end_tick", None)
        clean_spans.append(d)
    payload = json.dumps({"id": ep.id, "spans": clean_spans}, ensure_ascii=False, indent=1)
    return (
        f"{SYSTEM_INSTRUCTIONS}\n\n"
        f"Retime this episode into a causally-valid multi-stream DAG:\n\n{payload}"
    )


phase("retime_fanout")
results = await parallel(
    batch,
    lambda ep: agent(
        prompt=make_prompt(ep),
        schema=SPAN_SCHEMA,
        role=f"Retime {ep.id}",
        model=model_tier,
    ),
)

phase("verify_and_save")
verified = []
rejected = 0
for ep, res in zip(batch, results):
    try:
        new_ep = Episode.from_dict(
            {
                "id": f"{ep.id}:retimed",
                "source": f"{ep.source}_retimed",
                "system_context": ep.system_context,
                "source_meta": {**ep.source_meta, "retimed_from": ep.id},
                "spans": res["spans"],
            }
        )
        schedule_asap(new_ep)
        rep = verify_causality(new_ep)
        if not rep.ok:
            raise ValueError(str(rep.violations[:3]))
        verified.append(new_ep)
        log(
            f"OK {new_ep.id}: ticks={rep.stats.total_ticks} "
            f"talk_work={rep.stats.talk_while_work_ticks} "
            f"think_talk={rep.stats.think_while_talk_ticks}"
        )
    except Exception as exc:
        rejected += 1
        log(f"REJECT {ep.id}: {exc}")

n = write_episodes_jsonl(out_path, verified)
print(
    json.dumps(
        {
            "written": n,
            "rejected": rejected,
            "out_path": str(out_path),
        },
        indent=2,
    )
)

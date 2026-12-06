"""Dynamic run_workflow script: synthesize high-signal 7-channel multi-stream episodes.

Targets patterns that are rare or absent in sequential logs:
1. Talk-while-working (concurrent user_output progress + tool_calls + thinking)
2. Speculative/incomplete-info thinking while a long user prompt is still arriving
3. Mid-stream user interrupts / course-corrections while tools are in flight
4. Multi-agent peer collaboration (agent_msg_output + agent_msg_input overlapping
   with local tool_calls and user_output updates)
5. Tool error recovery while keeping the user calmly informed
6. Crisp silence discipline (staying silent while waiting on slow tools/peers,
   no hallucinating results before tool_input arrives!)

Every synthesized episode is verified by ``schedule_asap`` + ``verify_causality``
before being written to ``out_path``.
"""

import json
import sys
from pathlib import Path

ROOT = Path(WORKSPACES[0])
sys.path.insert(0, str(ROOT / "tools/multistream-data"))

from causality import schedule_asap, verify_causality
from schema import Episode, write_episodes_jsonl

out_path = Path(args.get("out_path", ROOT / "data/multistream/ir/synthetic_v1.jsonl"))
model_tier = str(args.get("model", "flash"))

SCENARIOS = [
    (
        "syn_talk_while_work_debug",
        "User asks to diagnose why a Rust cargo test is failing in CI. The model acknowledges immediately on user_output (eom=false) while firing two parallel tool_calls (git_log + run_test) and thinking concurrently. When the first tool returns, it updates the user while waiting for the second, then gives the final fix.",
    ),
    (
        "syn_speculative_think_long_prompt",
        "User sends a long multi-part request about optimizing GPU memory bandwidth and adding a CLI flag. At fraction=0.4 of user_input, the model starts tentative speculative thinking ('Sounds like a GPU memory issue so far, waiting to see the rest of their constraints...'), then once user_input finishes (after_end), it refines its plan, talks while calling read_file and grep in parallel.",
    ),
    (
        "syn_user_interrupt_mid_tool",
        "User asks to refactor module A. Model starts thinking, acknowledges, and calls read_file on module A. While the tool is running / just returned, user sends a second user_input ('Wait, actually skip module A and check module B's parser bug first'). Model immediately pivots in thinking, acknowledges the pivot on user_output, and calls read_file on module B.",
    ),
    (
        "syn_multi_agent_collab_parallel",
        "User asks for a security audit AND performance benchmark of an HTTP server. Model simultaneously delegates the security audit to a peer agent on agent_msg_output, runs local benchmark tool_calls on tool_calls, and tells the user both tracks are underway on user_output. When tool_input finishes first, model reports benchmark numbers while waiting for agent_msg_input; when peer replies, model synthesizes both.",
    ),
    (
        "syn_tool_error_recovery",
        "User asks to inspect a Docker container's logs and restart it if OOM-killed. First tool_call fails with is_error=true (permission denied / wrong container name). Model stays calm, thinks through fallback, informs user of the snag on user_output (eom=false) while firing a corrected list_containers tool_call, then fetches logs and reports clearly.",
    ),
    (
        "syn_peer_two_way_negotiation",
        "Coordinator model works with two peer agents ('db-worker' and 'api-worker') via agent_msg_output/agent_msg_input to coordinate a schema migration while answering a live user question about downtime on user_output and checking git status via tool_calls.",
    ),
    (
        "syn_crisp_silence_discipline",
        "User asks a quick factual question that requires running a single calculation tool. Model thinks briefly, fires the tool_call, stays SILENT on user_output until tool_input arrives (no premature guessing!), then delivers a concise answer.",
    ),
    (
        "syn_streaming_code_review",
        "User asks for a review of a pull request diff. Model fetches the diff via tool_calls while explaining its review checklist to the user; once the diff arrives on tool_input, model thinks through two bugs in parallel with streaming its structured review on user_output, and dispatches a quick test-run tool_call to verify one suspicion.",
    ),
]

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

PROMPT_TEMPLATE = """Create a realistic, richly-detailed, causally-strict 7-channel multi-stream episode for Inkspren.

Scenario ({scenario_id}):
{desc}

Channels & content formats:
- user_input: kind="text", content=str
- agent_msg_input: kind="peer_msg", content={{"peer": str, "text": str}}
- tool_input: kind="tool_result", content={{"name": str, "call_id": str, "content": str, "is_error": bool}}
- thinking: kind="thinking", content=str
- user_output: kind="text", content=str
- agent_msg_output: kind="peer_msg", content={{"peer": str, "text": str}}
- tool_calls: kind="tool_call", content={{"name": str, "arguments": dict, "call_id": str}}

HARD CAUSALITY RULES:
1. Every span after the initial user_input MUST list explicit `depends_on` edges.
2. NEVER reference info from a span before it has arrived (`after_end`). Only use `after_fraction` for tentative/incomplete-info thinking that explicitly acknowledges not having seen the rest yet!
3. Every `tool_result` MUST have `{{"span_id": matching_tool_call_id, "mode": "after_end"}}` and matching `call_id`.
4. Every `agent_msg_input` replying to a peer MUST depend `after_end` on its `agent_msg_output`.
5. Use `eom: false` for intermediate streaming chunks and `eom: true` on the final chunk of a turn.
6. Keep utterances crisp, realistic, and technical (no fluff). Do NOT include start_tick/end_tick.

Return ONLY `{{"spans": [...]}}` via the finish tool."""

phase("synthesize_fanout")
results = await parallel(
    SCENARIOS,
    lambda item: agent(
        prompt=PROMPT_TEMPLATE.format(scenario_id=item[0], desc=item[1]),
        schema=SPAN_SCHEMA,
        role=f"Synthesize {item[0]}",
        model=model_tier,
    ),
)

phase("verify_and_save")
verified = []
rejected = 0
for (sid, desc), res in zip(SCENARIOS, results):
    try:
        ep = Episode.from_dict(
            {
                "id": f"synthetic:{sid}",
                "source": "synthetic",
                "source_meta": {"scenario": sid, "description": desc},
                "spans": res["spans"],
            }
        )
        schedule_asap(ep)
        rep = verify_causality(ep)
        if not rep.ok:
            raise ValueError(str(rep.violations[:3]))
        verified.append(ep)
        log(
            f"OK {ep.id}: ticks={rep.stats.total_ticks} "
            f"talk_work={rep.stats.talk_while_work_ticks} "
            f"think_talk={rep.stats.think_while_talk_ticks} "
            f"multi_out={rep.stats.multi_output_ticks}"
        )
    except Exception as exc:
        rejected += 1
        log(f"REJECT {sid}: {exc}")

n = write_episodes_jsonl(out_path, verified)
print(json.dumps({"written": n, "rejected": rejected, "out_path": str(out_path)}, indent=2))

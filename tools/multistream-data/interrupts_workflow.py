"""Dynamic run_workflow script: generate & adapt 'model interrupts user' episodes.

Covers both:
1. Synthetic full-duplex model-interrupt scenarios:
   - Catching a destructive command mid-sentence (safety/mistake catch)
   - Urgent tool_input / peer alert arriving while user is still typing
   - Polite false-premise / already-fixed interjection during a long user explanation
   - Clarifying a typo/wrong path/wrong branch before the user finishes dictating steps
   - Quick backchannel ("Yep, seeing that file now — keep going") while user explains
   - Stopping a user from pasting a secret/prod key mid-prompt
2. Natural Polytoken turns where the assistant corrected a premise or flagged
   an urgent finding, adapted into causally-strict mid-utterance interjections
   (using `after_fraction` so the model NEVER reacts before the triggering
   phrase has actually arrived!).

Every episode is gated by `schedule_asap` + `verify_causality`.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(WORKSPACES[0])
sys.path.insert(0, str(ROOT / "tools/multistream-data"))

from causality import schedule_asap, verify_causality
from schema import Episode, read_episodes_jsonl, write_episodes_jsonl

out_path = Path(args.get("out_path", ROOT / "data/multistream/ir/model_interrupts_v1.jsonl"))
polytoken_path = Path(args.get("polytoken_path", ROOT / "data/multistream/ir/polytoken_all.jsonl"))
n_natural = int(args.get("n_natural", 4))
model_tier = str(args.get("model", "flash"))

SYNTHETIC_INTERRUPT_SCENARIOS = [
    (
        "int_destructive_cmd_catch",
        "User starts typing a long instruction: 'Go ahead and run `git push --force origin main` on the release repo, and after that also delete the backup tag v2.4 and trigger the deploy pipeline...' As soon as `git push --force origin main` arrives (after_fraction=0.38 on u0), the model immediately thinks 'Whoa, force-pushing main!' and interrupts on user_output ('Hold on — pause on `git push --force origin main`! Let me check if anyone else pushed commits first.') while firing a read-only `git_fetch_status` tool_call. User then reacts in u1 ('Oh good catch, yeah check first before touching main').",
    ),
    (
        "int_urgent_tool_alert_mid_user",
        "Turn 1: User asks to start a long benchmark build (`tc0`). While `tr0` (tool_input) arrives later with an urgent OOM / segfault crash, the user is simultaneously in the middle of typing a long follow-up message `u1` about documentation formatting. The model immediately interrupts `u1` on `user_output` (depends on `tr0` after_end AND `u1` after_fraction=0.35) to warn about the crash while still noting it heard the docs request, then handles both cleanly.",
    ),
    (
        "int_false_premise_already_fixed",
        "User begins a detailed multi-sentence explanation of a workaround: 'Since our HIP kernel still doesn't support FP16 accumulation on gfx1201, we'll need to rewrite the entire reduction pass in FP32 and double the shared memory budget, then update all the benchmarks...' Right after 'doesn't support FP16 accumulation on gfx1201' arrives (after_fraction=0.40 on u0), the model interrupts politely on user_output ('Quick interjection — we actually landed FP16 accumulation on gfx1201 in commit 8b41c2 yesterday, so we don't need the FP32 rewrite! Let me double-check the exact file while you finish.') and fires `grep` on `tool_calls`. User responds in u1 ('Oh nice, didn't realize that merged — let's check if it's enabled by default then').",
    ),
    (
        "int_urgent_peer_alert_mid_user",
        "A peer agent (`security-scanner`) was dispatched earlier (`po0`). While the user is typing a long message `u1` planning next week's UI polish, `pi0` (`agent_msg_input`) arrives from `security-scanner` reporting an exposed unauthenticated admin endpoint. Model immediately interrupts the user on `user_output` to surface the high-severity peer finding while acknowledging their UI note.",
    ),
    (
        "int_wrong_env_catch",
        "User is dictating a database migration sequence: 'First connect to `prod-us-east-primary`, drop the `sessions_old` table, then backfill from the CSV dump and verify row counts...' Right after `prod-us-east-primary` and `drop` arrive (after_fraction=0.35), model interrupts on `user_output` ('Wait — did you mean `staging-us-east`? You said `prod-us-east-primary` before `drop`.') without running any destructive tool! User replies in u1 ('Yikes, yes, staging! Thanks for catching that.').",
    ),
    (
        "int_backchannel_while_user_explains",
        "User is explaining a multi-part architecture bug across 3 files. Halfway through `u0` (after_fraction=0.45), after the first file (`src/router.rs`) is mentioned, model does a brief non-disruptive backchannel on `user_output` ('Got it, pulling up `src/router.rs` while you finish...') AND starts `read_file` on `src/router.rs` on `tool_calls` — all before `u0` ends! Once `u0` finishes and `tr0` arrives, model answers with full context.",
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

SYN_PROMPT = """Create a realistic, causally-strict 7-channel multi-stream episode demonstrating the MODEL INTERRUPTING THE USER.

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

STRICT CAUSALITY RULES FOR MODEL INTERRUPTS:
1. When the model interrupts `u0` mid-utterance, BOTH the interrupting `thinking` AND the interrupting `user_output` MUST start while `u0` is still streaming!
   - Put `{{"span_id": "u0", "mode": "after_fraction", "fraction": F}}` on `th0` (where `F` is strictly AFTER the triggering phrase in `u0`, e.g. `0.38`–`0.45`).
   - Put `{{"span_id": "u0", "mode": "after_fraction", "fraction": F}}` AND `{{"span_id": "th0", "mode": "after_start", "offset": 2}}` on the interrupting `user_output`! NEVER put `mode: "after_end"` on `th0` for an interrupting `user_output` — otherwise `user_output` waits until `thinking` finishes and misses the interruption!
2. The interrupting `thinking` and `user_output` MUST ONLY reference text from the FIRST `F` fraction of `u0` — NEVER mention anything from the tail of `u0` that hasn't arrived yet!
3. Any follow-up `user_input` (`u1`) reacting to the model's interruption MUST depend `after_end` on the interrupting `user_output` span (and `after_end` on `u0`).
4. Every `tool_result` MUST have `{{"span_id": matching_tool_call_id, "mode": "after_end"}}` and matching `call_id`.
5. Tag interrupting spans with `"model_interrupt"` (plus `"talk_while_work"` / `"think_while_talk"` where applicable).
6. Do NOT include start_tick/end_tick. Return ONLY `{{"spans": [...]}}` via the finish tool."""

ADAPT_PROMPT = """Adapt this real Polytoken trace into a causally-strict 7-channel MODEL-INTERRUPTS-USER episode.

Look for the moment where the user gives a longer explanation/request and the assistant either:
- catches a mistake / wrong assumption / already-handled detail early, OR
- starts pulling up the exact file/tool mentioned in the first half of the user's message while giving a brief backchannel interjection ("Got it, pulling that up while you finish...").

STRICT CAUSALITY RULES:
1. Keep the real technical substance and FULL untruncated tool outputs!
2. Use `{{"span_id": "u0", "mode": "after_fraction", "fraction": F}}` ONLY for an interjection/backchannel that references ONLY what appeared in the first `F` fraction of `u0` (never leak later parts of `u0`!).
3. Every `tool_result` MUST depend `after_end` on its matching `tool_call` with matching `call_id`.
4. Tag interrupting spans with `"model_interrupt"`.
5. Do NOT include start_tick/end_tick. Return ONLY `{{"spans": [...]}}` via the finish tool.

Source episode:
{payload}"""

# Mine natural Polytoken candidates: long user_input (>220 chars) where assistant
# corrects/interjects or immediately grabs a file mentioned early in the prompt.
phase("mine_natural_interrupt_candidates")
natural_candidates = []
if polytoken_path.exists() and n_natural > 0:
    corr_re = re.compile(r"\b(actually|wait|heads up|good news|already|careful|note that|caveat)\b", re.I)
    for ep in read_episodes_jsonl(polytoken_path):
        raw_len = len(json.dumps(ep.to_dict(), ensure_ascii=False))
        if raw_len > 14000:
            continue
        u_spans = [s for s in ep.spans if s.channel == "user_input" and isinstance(s.content, str)]
        o_spans = [s for s in ep.spans if s.channel == "user_output" and isinstance(s.content, str)]
        if not u_spans or not o_spans:
            continue
        if len(u_spans[0].content) >= 220 and any(corr_re.search(o.content[:250]) for o in o_spans):
            natural_candidates.append(ep)
            if len(natural_candidates) >= n_natural:
                break
log(f"Found {len(natural_candidates)} natural Polytoken interrupt-adaptable candidates")


def _strip_ticks(ep):
    clean = []
    for s in ep.spans:
        d = s.to_dict()
        d.pop("start_tick", None)
        d.pop("end_tick", None)
        clean.append(d)
    return json.dumps({"id": ep.id, "spans": clean}, ensure_ascii=False, indent=1)


tasks = []
for sid, desc in SYNTHETIC_INTERRUPT_SCENARIOS:
    tasks.append(("synthetic", sid, desc, SYN_PROMPT.format(scenario_id=sid, desc=desc)))
for ep in natural_candidates:
    tasks.append(
        ("polytoken_interrupt", f"{ep.id}:interrupt", ep.id, ADAPT_PROMPT.format(payload=_strip_ticks(ep)))
    )

phase("generate_interrupts_fanout")
results = await parallel(
    tasks,
    lambda t: agent(
        prompt=t[3],
        schema=SPAN_SCHEMA,
        role=f"Interrupt {t[1]}",
        model=model_tier,
    ),
)

phase("verify_and_save")
verified = []
rejected = 0
for (src, eid, meta_desc, _), res in zip(tasks, results):
    try:
        ep = Episode.from_dict(
            {
                "id": f"interrupt:{eid}" if src == "synthetic" else eid,
                "source": "synthetic_interrupt" if src == "synthetic" else "polytoken_interrupt",
                "source_meta": {"origin": meta_desc},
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
            f"think_talk={rep.stats.think_while_talk_ticks}"
        )
    except Exception as exc:
        rejected += 1
        log(f"REJECT {eid}: {exc}")

n = write_episodes_jsonl(out_path, verified)
print(json.dumps({"written": n, "rejected": rejected, "out_path": str(out_path)}, indent=2))

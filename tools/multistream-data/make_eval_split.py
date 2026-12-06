#!/usr/bin/env python3
"""Build a frozen, deterministic, cross-sectional held-out eval suite.

Selects a stratified set of episodes spanning every multi-stream feature:
  - Polytoken retimed (tool calls + multi-agent peer messaging)
  - Model-interrupts-user (synthetic + natural Polytoken)
  - Synthetic 7-channel multi-stream (talk-while-work, peer collab, silence discipline)
  - SWE-smith retimed coding-agent trajectories
  - DuplexGen spoken full-duplex dialogues (retimed)
  - UltraChat multi-turn chats (retimed)
  - Dolphin-R1 reasoning chats
  - Local Harbor Inkspren agent sessions
  - JonasGeiping/stream-data grounded cognitive streams

Writes:
  - <out-dir>/held_out_eval_v1.ir.jsonl      (model-agnostic IR)
  - <out-dir>/held_out_ids.txt               (exact + base IDs to exclude from train!)
  - <out-dir>/held_out_eval_v1.manifest.json (per-source & per-feature breakdown)
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from schema import Episode, read_episodes_jsonl, write_episodes_jsonl

DEFAULT_QUOTAS: list[tuple[str, list[str], int]] = [
    ("polytoken_retimed", ["polytoken_retimed_batch0.jsonl", "polytoken_retimed_batch1.jsonl", "polytoken_retimed_batch2.jsonl"], 8),
    ("model_interrupts", ["model_interrupts_v1.jsonl", "model_interrupts_v2.jsonl"], 6),
    ("synthetic", ["synthetic_v1.jsonl"], 3),
    ("swe_smith_retimed", ["swe_smith_retimed_batch0.jsonl"], 4),
    ("duplexgen_retimed", ["duplexgen_retimed_batch0.jsonl"], 6),
    ("interactspeech", ["interactspeech_2000.jsonl"], 6),
    ("ultrachat_retimed", ["ultrachat_retimed_batch0.jsonl"], 6),
    ("dolphin_r1", ["dolphin_r1_500.jsonl"], 6),
    ("harbor_bench", ["harbor_bench.jsonl"], 5),
    ("stream_data", ["stream_data.jsonl"], 6),
]


def _base_id(ep_id: str) -> str:
    for suffix in (":retimed", ":interrupt"):
        if ep_id.endswith(suffix):
            return ep_id[: -len(suffix)]
    return ep_id


def main() -> None:
    ap = argparse.ArgumentParser(description="Create frozen stratified held-out eval suite")
    ap.add_argument("--ir-dir", type=Path, default=Path("data/multistream/ir"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/multistream/eval"))
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    selected: list[Episode] = []
    seen_base_ids: set[str] = set()
    by_bucket: dict[str, int] = {}

    for bucket, filenames, quota in DEFAULT_QUOTAS:
        pool: list[Episode] = []
        for fn in filenames:
            p = args.ir_dir / fn
            if p.exists():
                pool.extend(read_episodes_jsonl(p))
        rng.shuffle(pool)
        taken = 0
        for ep in pool:
            bid = _base_id(ep.id)
            if bid in seen_base_ids:
                continue
            seen_base_ids.add(bid)
            selected.append(ep)
            taken += 1
            if taken >= quota:
                break
        by_bucket[bucket] = taken

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ir_out = args.out_dir / "held_out_eval_v1.ir.jsonl"
    ids_out = args.out_dir / "held_out_ids.txt"
    manifest_out = args.out_dir / "held_out_eval_v1.manifest.json"

    n = write_episodes_jsonl(ir_out, selected)
    # Record BOTH exact IDs and base IDs (so neither raw nor retimed versions leak into train!).
    exclude_ids = sorted({ep.id for ep in selected} | {_base_id(ep.id) for ep in selected})
    ids_out.write_text("\n".join(exclude_ids) + "\n", encoding="utf-8")

    # Feature cross-section coverage check.
    has_tool = sum(1 for e in selected if any(s.channel == "tool_calls" for s in e.spans))
    has_peer = sum(1 for e in selected if any(s.channel in ("agent_msg_output", "agent_msg_input") for s in e.spans))
    has_think = sum(1 for e in selected if any(s.channel == "thinking" for s in e.spans))
    has_interrupt = sum(1 for e in selected if any("model_interrupt" in s.tags for s in e.spans))
    has_partial_dep = sum(
        1 for e in selected if any(d.mode in ("after_fraction", "after_start") for s in e.spans for d in s.depends_on)
    )

    manifest = {
        "seed": args.seed,
        "total_episodes": n,
        "by_bucket": by_bucket,
        "feature_coverage": {
            "has_tool_calls": has_tool,
            "has_peer_channels": has_peer,
            "has_thinking": has_think,
            "has_model_interrupt": has_interrupt,
            "has_partial_or_concurrent_deps": has_partial_dep,
        },
        "ir_path": str(ir_out),
        "exclude_ids_path": str(ids_out),
    }
    manifest_out.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

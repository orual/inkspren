#!/usr/bin/env python3
"""Render & verify IR episodes into native Inkspren 7-channel teacher-forced JSONL.

Reads one or more model-agnostic IR JSONL files, tokenizes every span with
inkspren-core's native GGUF tokenizer, re-runs ASAP topological scheduling on
exact token lengths, enforces hard causality verification on 100% of episodes,
and writes train/val splits plus a dataset stats manifest.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from render import (
    DEFAULT_GGUF,
    DEFAULT_TOKENIZE_BIN,
    INKLING_NATIVE,
    INKLING_STOCK,
    NativeInksprenTokenizer,
    render_episode,
)
from schema import read_episodes_jsonl


def main() -> None:
    ap = argparse.ArgumentParser(description="Render IR JSONL into native 7-channel tick dataset")
    ap.add_argument("--inputs", type=Path, nargs="+", required=True, help="IR JSONL files")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--model", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--tokenize-bin", type=Path, default=DEFAULT_TOKENIZE_BIN)
    ap.add_argument("--profile", choices=("native", "stock"), default="native")
    ap.add_argument(
        "--delimiter-mode",
        choices=("continuous", "per_turn", "bookend_silence"),
        default="continuous",
    )
    ap.add_argument("--dual-silence", action="store_true", help="Emit <sh_sil> (200011) on initial gap ticks -> <l_sil> (200007)")
    ap.add_argument("--short-silence-ticks", type=int, default=1, help="Number of leading gap ticks emitted as <sh_sil> when --dual-silence")
    ap.add_argument("--enrich-system-prompts", action="store_true", help="Apply compositional system_context variation to promptless/boilerplate episodes")
    ap.add_argument("--prompt-dropout", type=float, default=0.25, help="Fraction of promptless episodes left empty when --enrich-system-prompts")
    ap.add_argument("--add-turn0-thinking", action="store_true", help="Inject strictly causal th0_spec at 35%% of long Turn-0 user prompts")
    ap.add_argument("--no-eom-overlap", action="store_true")
    ap.add_argument("--max-ticks", type=int, default=0, help="0 = no tick cap")
    ap.add_argument("--max-kv", type=int, default=0, help="0 = no non-silent KV cap")
    ap.add_argument("--silence-keep-prob", type=float, default=0.25)
    ap.add_argument("--val-fraction", type=float, default=0.05)
    ap.add_argument(
        "--exclude-ids",
        type=Path,
        default=None,
        help="Optional newline-delimited file of episode IDs (and base IDs) to exclude from train/val",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    profile = INKLING_NATIVE if args.profile == "native" else INKLING_STOCK
    args.out_dir.mkdir(parents=True, exist_ok=True)

    excluded: set[str] = set()
    if args.exclude_ids is not None and args.exclude_ids.exists():
        excluded = {
            line.strip()
            for line in args.exclude_ids.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        print(f"Loaded {len(excluded)} excluded IDs from {args.exclude_ids}")

    def _is_excluded(ep_id: str) -> bool:
        if ep_id in excluded:
            return True
        for suffix in (":retimed", ":interrupt"):
            if ep_id.endswith(suffix) and ep_id[: -len(suffix)] in excluded:
                return True
        return False

    all_ir = []
    skipped_excluded = 0
    for p in args.inputs:
        eps = read_episodes_jsonl(p)
        kept = [e for e in eps if not _is_excluded(e.id)]
        skipped_excluded += len(eps) - len(kept)
        print(f"Loaded {len(kept)}/{len(eps)} IR episodes from {p}")
        all_ir.extend(kept)

    rng = random.Random(args.seed)
    rng.shuffle(all_ir)
    n_val_target = max(1, int(len(all_ir) * args.val_fraction)) if (len(all_ir) > 1 and args.val_fraction > 0) else 0

    train_path = args.out_dir / "train.jsonl"
    val_path = args.out_dir / "val.jsonl"

    skipped_ticks = 0
    skipped_kv = 0
    errors = 0
    train_count = 0
    val_count = 0
    by_source: dict[str, int] = {}
    total_ticks = 0
    total_talk_work = 0
    total_think_talk = 0
    total_multi_out = 0

    with (
        NativeInksprenTokenizer(args.model, args.tokenize_bin) as tk,
        train_path.open("w", encoding="utf-8") as f_train,
        val_path.open("w", encoding="utf-8") as f_val,
    ):
        if args.enrich_system_prompts:
            from enrich_system_prompts import synthesize_system_context, synthesize_system_think
            for ep in all_ir:
                ep_dict = ep.to_dict()
                ep.system_context = synthesize_system_context(
                    ep_dict, seed=args.seed, dropout=args.prompt_dropout
                )
                if not str(ep.source_meta.get("system_think") or "").strip():
                    sys_think = synthesize_system_think(
                        ep_dict, ep.system_context, seed=args.seed
                    )
                    if sys_think:
                        ep.source_meta["system_think"] = sys_think

        if args.add_turn0_thinking:
            from add_turn0_thinking import process_episodes
            all_ir, t0_stats = process_episodes(all_ir, mode="fast", seed=args.seed)
            print(f"[turn0] injected causal th0_spec: {t0_stats}", flush=True)

        for idx, ep in enumerate(all_ir):
            try:
                rec = render_episode(
                    ep,
                    tk,
                    profile=profile,
                    reschedule=True,
                    silence_keep_prob=args.silence_keep_prob,
                    delimiter_mode=args.delimiter_mode,
                    dual_silence=args.dual_silence,
                    short_silence_ticks=args.short_silence_ticks,
                    allow_eom_overlap=not args.no_eom_overlap,
                    seed=args.seed,
                )
            except Exception as exc:
                errors += 1
                if errors <= 10:
                    print(f"[WARN] skipped {ep.id}: {exc}", flush=True)
                continue

            if args.max_ticks and rec["num_ticks"] > args.max_ticks:
                skipped_ticks += 1
                continue
            if args.max_kv and rec["num_non_silent_keys"] > args.max_kv:
                skipped_kv += 1
                continue

            line = json.dumps(rec, ensure_ascii=False) + "\n"
            if val_count < n_val_target:
                f_val.write(line)
                val_count += 1
            else:
                f_train.write(line)
                train_count += 1

            by_source[rec["source"]] = by_source.get(rec["source"], 0) + 1
            total_ticks += rec["num_ticks"]
            total_talk_work += rec["stats"]["talk_while_work_ticks"]
            total_think_talk += rec["stats"]["think_while_talk_ticks"]
            total_multi_out += rec["stats"]["multi_output_ticks"]

            if (train_count + val_count) % 1000 == 0:
                print(
                    f"[render] {train_count + val_count}/{len(all_ir)} episodes "
                    f"({total_ticks:,} ticks, errors={errors})",
                    flush=True,
                )

    manifest = {
        "profile": profile.name,
        "delimiter_mode": args.delimiter_mode,
        "dual_silence": args.dual_silence,
        "short_silence_ticks": args.short_silence_ticks if args.dual_silence else 0,
        "enrich_system_prompts": args.enrich_system_prompts,
        "allow_eom_overlap": not args.no_eom_overlap,
        "total_rendered": train_count + val_count,
        "train_count": train_count,
        "val_count": val_count,
        "skipped_excluded": skipped_excluded,
        "skipped_ticks": skipped_ticks,
        "skipped_kv": skipped_kv,
        "errors": errors,
        "by_source": by_source,
        "total_ticks": total_ticks,
        "multi_output_ticks": total_multi_out,
        "talk_while_work_ticks": total_talk_work,
        "think_while_talk_ticks": total_think_talk,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

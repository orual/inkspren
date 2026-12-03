"""Curated high-signal long-context dataset builder for Lightning Indexer distillation.

Mixes real long-context documents (repo-level code, long technical/book prose, LongBench-v2
contexts) with diverse synthetic multi-needle / ordinal-counting / cross-reference sequences
so the indexer learns both general long-context retrieval and scattered multi-needle recall.

Outputs JSONL files with {"id", "source", "text"} ready for inkspren teacher-tap extraction.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterator

NEEDLE_TEMPLATES = [
    (
        "code_symbol",
        "def compute_metric_{tag}_{idx}(values, weight={val}):\n"
        "    \"\"\"Calibration helper #{idx} for module {tag} (rev {rev}).\"\"\"\n"
        "    return sum(v * weight for v in values) / max(len(values), 1)\n",
        "Return the exact calibration weight and revision of the {ord} compute_metric_{tag} function.",
    ),
    (
        "config_patch",
        "[service.{tag}.node_{idx}]\n"
        "endpoint = \"https://node-{idx}.{tag}.internal:{port}\"\n"
        "max_inflight = {val}\n"
        "checksum = \"{rev}\"\n",
        "What is the exact checksum and max_inflight of the {ord} service.{tag} config block?",
    ),
    (
        "incident_log",
        "2026-11-{day:02d}T{hour:02d}:15:00Z WARN [{tag}] shard={idx} latency_ms={val} trace={rev} "
        "action=reroute_cold_pool\n",
        "Quote the exact trace ID and latency_ms from the {ord} WARN [{tag}] incident entry.",
    ),
    (
        "entity_note",
        "Entry {idx} ({tag}): Researcher {rev} recorded reading {val} units at sector {port}.\n",
        "State the exact reading and sector from the {ord} {tag} entry.",
    ),
]

FILLER_TOPICS = [
    "memory hierarchy", "distributed consensus", "compiler register allocation",
    "sparse matrix compression", "network congestion control", "filesystem journaling",
    "database query optimization", "floating point rounding", "cache coherence",
    "scheduler fairness", "garbage collection", "cryptographic hashing",
]


def _ordinal(n: int) -> str:
    if 10 <= (n % 100) <= 20:
        return f"{n}th"
    return f"{n}{({1: 'st', 2: 'nd', 3: 'rd'}).get(n % 10, 'th')}"


def generate_multi_needle_doc(rng: random.Random, target_chars: int = 96_000, n_needles: int = 8) -> dict:
    """Create a realistic long multi-needle + distractor document (~24k-32k tokens)."""
    kind, tmpl, q_tmpl = rng.choice(NEEDLE_TEMPLATES)
    tag = f"{rng.choice(['alpha', 'beta', 'delta', 'gamma', 'omega', 'sigma', 'kappa'])}_{rng.randint(10, 99)}"
    distractor_tags = [f"other_{rng.randint(100, 999)}" for _ in range(12)]

    # Build background filler paragraphs interleaved with distractor entries & target needles.
    n_slots = max(n_needles * 8, target_chars // 1200)
    needle_positions = sorted(rng.sample(range(2, n_slots - 2), n_needles))
    needle_set = {pos: idx + 1 for idx, pos in enumerate(needle_positions)}

    chunks: list[str] = []
    for slot in range(n_slots):
        if slot in needle_set:
            idx = needle_set[slot]
            rev = "".join(rng.choices("abcdef0123456789", k=8))
            chunks.append(
                tmpl.format(
                    tag=tag,
                    idx=idx,
                    val=rng.randint(100, 9999),
                    rev=rev,
                    port=rng.randint(8000, 9999),
                    day=rng.randint(1, 28),
                    hour=rng.randint(0, 23),
                )
            )
        elif rng.random() < 0.25:
            # Structurally identical distractor on a different tag (tests discrimination!)
            dtag = rng.choice(distractor_tags)
            rev = "".join(rng.choices("abcdef0123456789", k=8))
            chunks.append(
                tmpl.format(
                    tag=dtag,
                    idx=rng.randint(1, 12),
                    val=rng.randint(100, 9999),
                    rev=rev,
                    port=rng.randint(8000, 9999),
                    day=rng.randint(1, 28),
                    hour=rng.randint(0, 23),
                )
            )
        else:
            topic = rng.choice(FILLER_TOPICS)
            chunks.append(
                f"Section {slot}: Technical notes on {topic}. "
                f"Measurements across batch sizes {rng.randint(1, 64)} to {rng.randint(65, 512)} "
                f"show throughput scaling bounded by memory bandwidth ({rng.randint(200, 900)} GB/s) "
                f"and L2 residency ({rng.randint(16, 96)} MiB). "
                + ("Additional telemetry confirms stable tail latency under sustained load. " * 6)
            )

    target_k = rng.randint(1, n_needles)
    query = q_tmpl.format(tag=tag, ord=_ordinal(target_k))
    text = "\n\n".join(chunks) + f"\n\nUser Question: {query}\nAnswer:"
    return {"source": f"synth_{kind}_{n_needles}needle", "text": text[:target_chars + 4096]}


def stream_hf_long_docs(
    dataset_name: str,
    config: str | None,
    split: str,
    text_field: str,
    min_chars: int,
    max_chars: int,
    limit: int,
) -> Iterator[dict]:
    """Stream real long documents from HuggingFace datasets without downloading full archives."""
    from datasets import load_dataset

    kwargs = {"split": split, "streaming": True}
    ds = load_dataset(dataset_name, config, **kwargs) if config else load_dataset(dataset_name, **kwargs)
    count = 0
    for row in ds:
        text = row.get(text_field) or ""
        if not isinstance(text, str) or len(text) < min_chars:
            continue
        yield {"source": dataset_name, "text": text[:max_chars]}
        count += 1
        if count >= limit:
            break


def build_corpus(
    out_path: Path,
    *,
    n_real_docs: int = 400,
    n_synth_docs: int = 200,
    min_chars: int = 48_000,
    max_chars: int = 128_000,
    seed: int = 42,
) -> None:
    rng = random.Random(seed)
    rows: list[dict] = []

    # Real long-context sources (fallback gracefully if any dataset is unavailable).
    hf_sources = [
        ("princeton-nlp/prolong-data-64K", None, "train", "text", n_real_docs // 2),
        ("HuggingFaceFW/fineweb-edu", "sample-10BT", "train", "text", n_real_docs // 2),
    ]
    for ds_name, cfg, split, field, limit in hf_sources:
        if limit <= 0:
            continue
        try:
            got = 0
            for item in stream_hf_long_docs(ds_name, cfg, split, field, min_chars, max_chars, limit):
                rows.append(item)
                got += 1
            print(f"[data] loaded {got} long docs from {ds_name}", flush=True)
        except Exception as exc:
            print(f"[data] WARNING: skipped {ds_name}: {exc}", flush=True)

    # Synthetic multi-needle / ordinal-counting / cross-reference docs
    for i in range(n_synth_docs):
        n_needles = rng.choice([4, 6, 8, 10])
        rows.append(generate_multi_needle_doc(rng, target_chars=rng.randint(min_chars, max_chars), n_needles=n_needles))
    print(f"[data] generated {n_synth_docs} synthetic multi-needle docs", flush=True)

    rng.shuffle(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, r in enumerate(rows):
            f.write(json.dumps({"id": f"doc_{idx:05d}", **r}, ensure_ascii=False) + "\n")
    print(f"[data] wrote {len(rows)} documents to {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("distill_corpus.jsonl"))
    ap.add_argument("--real", type=int, default=400)
    ap.add_argument("--synth", type=int, default=200)
    ap.add_argument("--min-chars", type=int, default=48_000)
    ap.add_argument("--max-chars", type=int, default=128_000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    build_corpus(
        args.out,
        n_real_docs=args.real,
        n_synth_docs=args.synth,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

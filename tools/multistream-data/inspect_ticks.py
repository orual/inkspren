#!/usr/bin/env python3
"""Column-wise 7-channel token viewer for causality spot-checking.

Decodes every token ID at every tick using inkspren-core's native GGUF
tokenizer and renders a 7-column side-by-side view:

  tick | user_in | peer_in | tool_in || thinking | user_out | peer_out | tool_call

Accepts either:
  - A rendered tick-schedule JSONL file (e.g. data/multistream/rendered/pilot_v1/train.jsonl)
  - A model-agnostic IR JSONL file (rendered on the fly with Inkspren's native tokenizer)

Supports output formats:
  - table (aligned terminal table, default)
  - md    (GitHub-flavored Markdown table)
  - tsv   (tab-separated for spreadsheet / awk / visidata inspection)
  - jsonl (per-tick JSONL with decoded text per channel)
"""

from __future__ import annotations

import argparse
import json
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
from schema import Episode

SHORT_COLS = [
    "user_in",
    "peer_in",
    "tool_in",
    "thinking",
    "user_out",
    "peer_out",
    "tool_call",
]

SPECIAL_PRETTY = {
    "<|message_user|>": "<USR>",
    "<|message_model|>": "<MDL>",
    "<|message_system|>": "<SYS>",
    "<|message_tool|>": "<TOOL>",
    "<|content_text|>": "<TXT>",
    "<|content_thinking|>": "<THK>",
    "<|content_tool_error|>": "<ERR>",
    "<|content_invoke_tool_json|>": "<CALL>",
    "<|end_message|>": "<EOM>",
    "<|unused_200009|>": "<PEER>",
    "<|unused_200007|>": "·",
}


def _escape_piece(piece: str, *, pretty_special: bool = True, max_w: int = 0) -> str:
    if pretty_special and piece in SPECIAL_PRETTY:
        s = SPECIAL_PRETTY[piece]
    else:
        s = (
            piece.replace("\\", "\\\\")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\t", "\\t")
        )
    if max_w and len(s) > max_w:
        s = s[: max_w - 1] + "…"
    return s


def load_rendered_record(
    path: Path,
    *,
    episode_id: str | None,
    index: int,
    tk: NativeInksprenTokenizer,
    profile_name: str = "native",
    delimiter_mode: str = "continuous",
    allow_eom_overlap: bool = True,
) -> dict[str, Any]:
    target: dict[str, Any] | None = None
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if episode_id is not None:
                if obj.get("id") == episode_id or episode_id in str(obj.get("id", "")):
                    target = obj
                    break
            elif i == index:
                target = obj
                break
    if target is None:
        raise SystemExit(f"Episode not found (id={episode_id!r}, index={index}) in {path}")

    # If this is an IR episode (has "spans" instead of "ticks"), render on the fly.
    if "ticks" not in target and "spans" in target:
        ep = Episode.from_dict(target)
        profile = INKLING_NATIVE if profile_name == "native" else INKLING_STOCK
        return render_episode(
            ep,
            tk,
            profile=profile,
            reschedule=True,
            delimiter_mode=delimiter_mode,
            allow_eom_overlap=allow_eom_overlap,
        )
    return target


def decode_episode_columns(
    rec: dict[str, Any],
    tk: NativeInksprenTokenizer,
    *,
    silence_id: int = 200_007,
    start_tick: int = 0,
    max_ticks: int = 120,
    pretty_special: bool = True,
    show_ids: bool = False,
) -> list[tuple[int, list[str]]]:
    ticks = rec["ticks"]
    end_tick = len(ticks) if max_ticks <= 0 else min(len(ticks), start_tick + max_ticks)
    sliced = ticks[start_tick:end_tick]

    # Collect unique token IDs to decode in a single fast native batch call.
    unique_ids: set[int] = set()
    for row in sliced:
        for x in row["inputs"]:
            if x is not None and x != silence_id:
                unique_ids.add(int(x))
        for x in row["teacher"]:
            if x != silence_id:
                unique_ids.add(int(x))

    id_list = sorted(unique_ids)
    pieces_map: dict[int, str] = {}
    if id_list:
        pieces = tk.decode_pieces(id_list)
        pieces_map = dict(zip(id_list, pieces, strict=True))

    rows_out: list[tuple[int, list[str]]] = []
    for offset, row in enumerate(sliced):
        t = start_tick + offset
        cols: list[str] = []
        for x in row["inputs"]:
            if x is None or x == silence_id:
                cols.append("·")
            else:
                txt = _escape_piece(pieces_map[int(x)], pretty_special=pretty_special)
                cols.append(f"{txt}({x})" if show_ids else txt)
        for x in row["teacher"]:
            if x == silence_id:
                cols.append("·")
            else:
                txt = _escape_piece(pieces_map[int(x)], pretty_special=pretty_special)
                cols.append(f"{txt}({x})" if show_ids else txt)
        rows_out.append((t, cols))
    return rows_out


def format_table(
    rows: list[tuple[int, list[str]]],
    *,
    col_width: int = 16,
    skip_all_silent: bool = False,
    only_transitions: bool = False,
) -> str:
    header = (
        f"{'tick':>5} | "
        + " | ".join(f"{c:<{col_width}}" for c in SHORT_COLS[:3])
        + " || "
        + " | ".join(f"{c:<{col_width}}" for c in SHORT_COLS[3:])
    )
    sep = "-" * len(header)
    lines = [header, sep]
    prev_active: tuple[bool, ...] | None = None
    skipped = 0

    for t, cols in rows:
        active = tuple(c != "·" for c in cols)
        if skip_all_silent and not any(active):
            skipped += 1
            continue
        if only_transitions and prev_active is not None and active == prev_active and sum(active) <= 1:
            skipped += 1
            continue
        if skipped:
            lines.append(f"  ... ({skipped} ticks omitted) ...")
            skipped = 0
        prev_active = active

        def cell(s: str) -> str:
            return s if len(s) <= col_width else s[: col_width - 1] + "…"

        left = " | ".join(f"{cell(c):<{col_width}}" for c in cols[:3])
        right = " | ".join(f"{cell(c):<{col_width}}" for c in cols[3:])
        lines.append(f"{t:>5} | {left} || {right}")

    if skipped:
        lines.append(f"  ... ({skipped} ticks omitted) ...")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Column-wise 7-channel token viewer")
    ap.add_argument("input", type=Path, help="Rendered or IR JSONL file")
    ap.add_argument("--episode-id", default=None, help="Match episode by ID (or substring)")
    ap.add_argument("--index", type=int, default=0, help="0-based episode index if no --episode-id")
    ap.add_argument("--start-tick", type=int, default=0)
    ap.add_argument("--max-ticks", type=int, default=120, help="0 = all ticks")
    ap.add_argument("--col-width", type=int, default=16)
    ap.add_argument("--format", choices=("table", "md", "tsv", "jsonl"), default="table")
    ap.add_argument("--raw-special", action="store_true", help="Show full <|...|> special token strings")
    ap.add_argument("--show-ids", action="store_true", help="Append (token_id) to each decoded piece")
    ap.add_argument("--skip-all-silent", action="store_true")
    ap.add_argument("--only-transitions", action="store_true", help="Collapse single-channel runs; show transitions & multi-channel overlaps")
    ap.add_argument("--profile", choices=("native", "stock"), default="native")
    ap.add_argument(
        "--delimiter-mode",
        choices=("continuous", "per_turn", "bookend_silence"),
        default="continuous",
    )
    ap.add_argument("--no-eom-overlap", action="store_true")
    ap.add_argument("--model", type=Path, default=DEFAULT_GGUF)
    ap.add_argument("--tokenize-bin", type=Path, default=DEFAULT_TOKENIZE_BIN)
    ap.add_argument("--out", type=Path, default=None, help="Optional output file path")
    args = ap.parse_args()

    with NativeInksprenTokenizer(args.model, args.tokenize_bin) as tk:
        rec = load_rendered_record(
            args.input,
            episode_id=args.episode_id,
            index=args.index,
            tk=tk,
            profile_name=args.profile,
            delimiter_mode=args.delimiter_mode,
            allow_eom_overlap=not args.no_eom_overlap,
        )
        rows = decode_episode_columns(
            rec,
            tk,
            start_tick=args.start_tick,
            max_ticks=args.max_ticks,
            pretty_special=not args.raw_special,
            show_ids=args.show_ids,
        )

    meta = (
        f"# Episode: {rec['id']} | source={rec.get('source')} | "
        f"ticks={rec['num_ticks']} | kv_keys={rec.get('num_non_silent_keys')} | "
        f"stats={rec.get('stats')}"
    )

    if args.format == "table":
        body = meta + "\n" + format_table(
            rows,
            col_width=args.col_width,
            skip_all_silent=args.skip_all_silent,
            only_transitions=args.only_transitions,
        )
    elif args.format == "md":
        hdr = "| tick | " + " | ".join(SHORT_COLS) + " |"
        sep = "|---:|" + "|".join(["---"] * 7) + "|"
        lines = [meta, "", hdr, sep]
        for t, cols in rows:
            esc = [c.replace("|", "\\|") for c in cols]
            lines.append(f"| {t} | " + " | ".join(esc) + " |")
        body = "\n".join(lines)
    elif args.format == "tsv":
        lines = ["tick\t" + "\t".join(SHORT_COLS)]
        for t, cols in rows:
            lines.append(f"{t}\t" + "\t".join(cols))
        body = "\n".join(lines)
    else:  # jsonl
        lines = []
        for t, cols in rows:
            obj = {"tick": t, **dict(zip(SHORT_COLS, cols, strict=True))}
            lines.append(json.dumps(obj, ensure_ascii=False))
        body = "\n".join(lines)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(body + "\n", encoding="utf-8")
        print(f"Wrote {len(rows)} decoded ticks to {args.out}")
    else:
        print(body)


if __name__ == "__main__":
    main()

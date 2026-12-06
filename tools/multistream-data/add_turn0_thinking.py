#!/usr/bin/env python3
"""Strictly causal Turn-0 speculative thinking injector for multi-stream IR episodes.

For long first user prompts (`len(u0) >= min_chars`, default 120) that do not
already have an early `thinking` span depending on `u0` via `after_fraction` or
`after_start`, this tool injects a concise, strictly-causal mid-prompt thought
`th0_spec` on `thinking` (`ch3`) starting at `after_fraction=0.35` of `u0`.

Hard causality guarantee:
  - ONLY the prefix `text[:int(len(text) * fraction)]` is ever inspected or sent
    to an LLM. Nothing past `fraction` (default 35%) of `u0` is ever read.
  - `th0_spec` is inserted before the first existing `thinking` span (if any),
    and `Dependency(span_id="th0_spec", mode="after_end")` is added to that
    first existing `thinking` span so there is zero channel overlap on `ch3`.
  - If `episode.source_meta.get("system_think")` is present, `render.py`
    automatically chains `__sys_think__` before the first thinking span.

Modes:
  - `--mode fast` (default): deterministic, zero API calls, extracts a clean
    topic/task phrase strictly from `prefix` and wraps it in varied orientation
    templates seeded by `episode.id`.
  - `--mode albedo`: concurrent `ThreadPoolExecutor` calls to the local Albedo
    proxy (`tools/eval/llm_judge.py::load_albedo_daemon()`, default model
    `codex/gpt-6.2-sol`), sending ONLY `system_context` + `prefix`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
import re
import sys
import urllib.request
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from causality import schedule_asap, verify_causality
from schema import Dependency, Episode, Span, read_episodes_jsonl, write_episodes_jsonl

DEFAULT_ALBEDO_MODEL = "codex/gpt-6.2-sol"
SPEC_SPAN_ID = "th0_spec"

# Trailing function words to strip when trimming a partial prefix clause.
_TRAILING_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "but",
        "by",
        "for",
        "from",
        "has",
        "have",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "so",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "to",
        "was",
        "were",
        "where",
        "which",
        "while",
        "who",
        "with",
        "would",
    }
)

_LEADING_FILLERS_RE = re.compile(
    r"^(?:"
    r"(?:hey|hi|hello|okay|ok|so|well|um|uh|actually|basically)[,\s]+|"
    r"(?:please\s+)?(?:can|could|would)\s+you\s+|"
    r"please\s+|"
    r"you\s+are\s+given\s+|"
    r"i(?:'m|\s+am)\s+trying\s+to\s+|"
    r"i\s+need\s+help\s+|"
    r"i(?:'d|\s+would)\s+suggest\s+we\s+|"
    r"i\s+think\s+(?:ultimately\s+)?|"
    r"we\s+need\s+to\s+|"
    r"your\s+task\s+is\s+to\s+"
    r")+",
    re.IGNORECASE,
)

_GENERAL_TEMPLATES = (
    "Reading the request about {topic} — waiting for the rest of the details before acting.",
    "Looks like they're asking about {topic}; listening for the full constraints.",
    "Noting {topic} from the start of the prompt — holding off until the full message arrives.",
    "Catching the setup around {topic}; waiting to hear the rest of the requirements.",
    "Tracking the opening details on {topic} — let me get the full context first.",
    "Sounds like this involves {topic}; staying quiet until they finish explaining.",
    "Starting to orient around {topic} — waiting for the remaining specifics before planning.",
    "Seeing {topic} in the opening lines; listening for the rest before jumping in.",
)

_PR_TEMPLATES = (
    "Reading the PR description about {topic} — waiting for the rest of the details before inspecting the repo.",
    "Looks like a repo issue involving {topic}; listening for the full repro and constraints.",
    "Noting the PR summary on {topic} — holding off until the full description finishes streaming.",
    "Parsing the opening of this PR report on {topic}; waiting for the remaining context before acting.",
)

_CODE_TEMPLATES = (
    "Looks like a technical task involving {topic} — waiting for the full specification before acting.",
    "Reading the opening requirements around {topic}; listening for the rest of the constraints.",
    "Noting {topic} from the start of the prompt — holding off on planning until the full spec arrives.",
    "Starting to parse the setup for {topic}; waiting for the remaining details.",
)

_GENERIC_FALLBACK_TEMPLATES = (
    "Reading the opening of the user's message — waiting for the rest of the details before acting.",
    "Listening to the start of the prompt; holding off until the full request arrives.",
    "Taking in the initial context — waiting for the full constraints before planning.",
    "Tracking the beginning of the request; staying quiet until they finish.",
)

_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]")


def _span_text(span: Span) -> str:
    if isinstance(span.content, str):
        return span.content
    if isinstance(span.content, dict):
        return str(span.content.get("text", ""))
    return str(span.content)


def _find_first_user_span(ep: Episode) -> Span | None:
    for s in ep.spans:
        if s.channel == "user_input":
            return s
    return None


def _has_early_thinking_on(ep: Episode, u0_id: str) -> bool:
    for s in ep.spans:
        if s.channel != "thinking":
            continue
        for dep in s.depends_on:
            if dep.span_id == u0_id and dep.mode in ("after_fraction", "after_start"):
                return True
    return False


def _is_eligible(ep: Episode, *, min_chars: int) -> tuple[bool, Span | None, str]:
    """Return (eligible, u0_span, u0_text) without inspecting anything beyond eligibility."""
    u0 = _find_first_user_span(ep)
    if u0 is None:
        return False, None, ""
    text = _span_text(u0)
    if len(text) < min_chars:
        return False, u0, text
    if _has_early_thinking_on(ep, u0.id):
        return False, u0, text
    if any(s.id == SPEC_SPAN_ID for s in ep.spans):
        return False, u0, text
    return True, u0, text


def _trim_incomplete_tail(prefix: str) -> str:
    """Drop a trailing mid-word fragment caused by hard character slicing."""
    if not prefix:
        return ""
    # If the slice ends on clean boundary punctuation or whitespace, keep as-is.
    if prefix[-1] in " \t\n\r.!?;:,。！？；：，)]}\"'`":
        return prefix.rstrip()
    # For predominantly CJK text without spaces, keep intact.
    if len(_CJK_RE.findall(prefix)) > len(prefix) * 0.3 and " " not in prefix[-12:]:
        return prefix.rstrip()
    # Otherwise drop the final potentially-truncated word if there is whitespace before it.
    last_ws = max(prefix.rfind(" "), prefix.rfind("\n"), prefix.rfind("\t"))
    if last_ws > 0:
        return prefix[:last_ws].rstrip()
    return prefix.rstrip()


def _clean_snippet(raw: str, max_len: int = 72) -> str:
    """Normalize and cleanly shorten a strictly-causal prefix snippet."""
    s = raw.strip()
    # Remove inline URLs inside parentheses or standalone URLs to keep thoughts crisp.
    s = re.sub(r"\(\s*https?://[^)\s]+\s*\)", "", s)
    s = re.sub(r"https?://\S+", "", s)
    # Remove unbalanced trailing backticks / brackets / quotes.
    if s.count("`") % 2 == 1:
        idx = s.rfind("`")
        s = s[:idx]
    # Strip markdown formatting markers without destroying snake_case identifiers.
    s = re.sub(r"[`*~]+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Strip leading markdown / list / quote markers.
    s = re.sub(r"^[\s#>*\-•\"'“”‘’]+", "", s).strip()
    s = _LEADING_FILLERS_RE.sub("", s).strip()
    s = re.sub(r"^[\s,:;\-—\"'“”]+", "", s).strip()

    # Prefer the first sentence if it is already informative (>= 18 chars).
    sent_m = re.search(r"(?:[.!?](?:\s|$)|[。！？])", s)
    if sent_m and sent_m.start() >= 18:
        s = s[: sent_m.start()].strip()

    # Cap length cleanly on a word/clause boundary.
    if len(s) > max_len:
        cut = s[:max_len]
        if len(_CJK_RE.findall(cut)) > len(cut) * 0.3 and " " not in cut[-10:]:
            # Trim at CJK punctuation if available.
            punc = max(cut.rfind("，"), cut.rfind("、"), cut.rfind("；"), cut.rfind(" "))
            s = cut[:punc].strip() if punc >= 12 else cut.strip()
        else:
            ws = cut.rfind(" ")
            s = cut[:ws].strip() if ws >= 16 else cut.strip()

    # Strip dangling trailing punctuation and function words.
    s = s.rstrip(" ,;:-—/\\([{\"'“‘")
    words = s.split()
    while len(words) > 3 and words[-1].lower().strip(".,;:()[]{}\"'") in _TRAILING_STOPWORDS:
        words.pop()
    s = " ".join(words).rstrip(" ,;:-—/\\([{\"'“‘")

    # Balance any unclosed opening parenthesis.
    if s.count("(") > s.count(")"):
        idx = s.rfind("(")
        if idx >= 12:
            s = s[:idx].rstrip(" ,;:-—")
    return s


def _extract_prefix_topic(prefix: str) -> tuple[str, str]:
    """Extract (topic, category) strictly from `prefix` ONLY.

    Categories: "pr", "code", "general".
    """
    safe = _trim_incomplete_tail(prefix)
    if not safe:
        return "", "general"

    # 1. PR description / SWE-smith style wrapper.
    if "<pr_description>" in safe:
        after = safe.split("<pr_description>", 1)[1].strip()
        lines = [ln.strip() for ln in after.splitlines() if ln.strip()]
        if lines:
            topic = _clean_snippet(lines[0], max_len=76)
            if len(topic) >= 8:
                return f'"{topic}"', "pr"

    # Strip <uploaded_files>...</uploaded_files> boilerplate if present without <pr_description>.
    cleaned = re.sub(r"<uploaded_files>.*?</uploaded_files>", " ", safe, flags=re.S)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned).strip()

    # Detect whether the prefix looks technical/coding-related.
    is_code = bool(
        re.search(
            r"```|`[^`]+`|\b(?:python|rust|c\+\+|cobol|erlang|cargo|debian|caffe|git|sql|api|async|function|script|build|install|compile|repo|file|class|method)\b|/[a-zA-Z0-9_.-]+/",
            safe,
            re.IGNORECASE,
        )
    )
    category = "code" if is_code else "general"

    # Prefer the first non-empty line with real content.
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    first_chunk = " ".join(lines[:2]) if lines else cleaned
    topic = _clean_snippet(first_chunk, max_len=72)
    if len(topic) < 6:
        return "", category

    # Lowercase leading word for natural embedding unless it looks like a proper noun / acronym / code / CJK.
    first_word = topic.split()[0] if topic.split() else ""
    if (
        len(first_word) >= 2
        and first_word[0].isupper()
        and first_word[1:].islower()
        and first_word not in {"I", "I'm", "I'd", "I've", "I'll", "Python", "Rust", "Erlang", "COBOL", "Debian", "Caffe", "Excel", "Java", "Go"}
        and not _CJK_RE.search(first_word)
    ):
        topic = topic[0].lower() + topic[1:]

    # Quote CJK snippets cleanly so they read naturally inside English inner monologue.
    if _CJK_RE.search(topic):
        topic = f'"{topic}"'

    return topic, category


def generate_fast_thought(prefix: str, *, episode_id: str, seed: int = 42) -> str:
    """Deterministically synthesize a strictly-causal mid-prompt thought from `prefix` ONLY."""
    digest = hashlib.sha256(f"{seed}:turn0:{episode_id}".encode("utf-8")).hexdigest()
    rng = random.Random(int(digest[:16], 16))
    topic, category = _extract_prefix_topic(prefix)
    if not topic:
        return rng.choice(_GENERIC_FALLBACK_TEMPLATES)
    if category == "pr":
        pool = _PR_TEMPLATES
    elif category == "code":
        pool = _CODE_TEMPLATES
    else:
        pool = _GENERAL_TEMPLATES
    return rng.choice(pool).format(topic=topic)


def _load_albedo_proxy() -> tuple[str, str]:
    eval_dir = REPO_ROOT / "tools" / "eval"
    if str(eval_dir) not in sys.path:
        sys.path.insert(0, str(eval_dir))
    from llm_judge import load_albedo_daemon  # type: ignore[import-not-found]

    return load_albedo_daemon()


def generate_albedo_thought(
    *,
    prefix: str,
    system_context: str | None,
    base_url: str,
    token: str,
    model: str = DEFAULT_ALBEDO_MODEL,
    reasoning_effort: str = "low",
    timeout_s: float = 60.0,
) -> str:
    """Call local Albedo proxy with ONLY `system_context` + `prefix` (first 35% of u0)."""
    sys_block = ""
    if system_context and system_context.strip():
        sys_block = f"=== SYSTEM CONTEXT ===\n{system_context.strip()[:1500]}\n\n"

    prompt = (
        "You are generating a mid-prompt inner-monologue thought for a full-duplex AI assistant.\n"
        "The user is STILL typing/speaking; you have ONLY received the partial prefix below.\n\n"
        "HARD CAUSALITY RULES:\n"
        "1. Write ONE crisp, natural inner-monologue sentence (8 to 22 words).\n"
        "2. Ground it ONLY in what is explicitly visible in the partial prefix below.\n"
        "3. NEVER speculate about, predict, or mention details not present in the prefix.\n"
        "4. Frame it as orienting to the opening topic while waiting for the rest of the message.\n"
        "5. Output ONLY the raw thought text — no quotes, no prefixes, no markdown.\n\n"
        f"{sys_block}"
        f"=== PARTIAL USER PROMPT PREFIX (STILL STREAMING) ===\n{prefix}\n"
    )

    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.4,
        "max_tokens": 128,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    req = urllib.request.Request(
        f"{base_url}/extensions/proxy/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    text = str(msg.get("content") or "").strip()
    # Strip surrounding quotes / newlines if the model added any.
    text = re.sub(r"\s+", " ", text).strip().strip("\"'")
    if len(text) > 240:
        cut = text[:240]
        ws = cut.rfind(" ")
        text = (cut[:ws] if ws > 40 else cut).rstrip(" ,;:-") + "."
    return text


def inject_turn0_thought(
    ep: Episode,
    *,
    u0: Span,
    thought: str,
    fraction: float = 0.35,
) -> Episode:
    """Inject `th0_spec` into `ep` and wire causal ordering on the `thinking` channel."""
    deps = [Dependency(span_id=u0.id, mode="after_fraction", fraction=fraction)]

    # Find first existing non-system thinking span (if any) and optional __sys_think__.
    first_th_idx: int | None = None
    for idx, s in enumerate(ep.spans):
        if s.channel == "thinking":
            if s.id == "__sys_think__":
                deps.append(Dependency(span_id=s.id, mode="after_end"))
                continue
            first_th_idx = idx
            break

    spec_span = Span(
        id=SPEC_SPAN_ID,
        channel="thinking",
        kind="thinking",
        content=thought,
        eom=False,
        depends_on=deps,
        tags=["speculative_think", "turn0_causal"],
    )

    new_spans: list[Span] = []
    inserted = False
    u0_idx = next(i for i, s in enumerate(ep.spans) if s.id == u0.id)

    for idx, s in enumerate(ep.spans):
        if first_th_idx is not None and idx == first_th_idx:
            new_spans.append(spec_span)
            inserted = True
            updated_deps = list(s.depends_on)
            if not any(d.span_id == SPEC_SPAN_ID for d in updated_deps):
                updated_deps.append(Dependency(span_id=SPEC_SPAN_ID, mode="after_end"))
            new_spans.append(
                Span(
                    id=s.id,
                    channel=s.channel,
                    kind=s.kind,
                    content=s.content,
                    eom=s.eom,
                    depends_on=updated_deps,
                    start_tick=None,
                    end_tick=None,
                    tags=list(s.tags),
                )
            )
            continue

        new_spans.append(
            Span(
                id=s.id,
                channel=s.channel,
                kind=s.kind,
                content=s.content,
                eom=s.eom,
                depends_on=list(s.depends_on),
                start_tick=None,
                end_tick=None,
                tags=list(s.tags),
            )
        )
        if first_th_idx is None and idx == u0_idx:
            new_spans.append(spec_span)
            inserted = True

    if not inserted:
        new_spans.append(spec_span)

    out_ep = Episode(
        id=ep.id,
        source=ep.source,
        spans=new_spans,
        system_context=ep.system_context,
        source_meta=dict(ep.source_meta),
        causality_verified=False,
        schema_version=ep.schema_version,
    )
    schedule_asap(out_ep)
    return out_ep


def process_episodes(
    episodes: list[Episode],
    *,
    mode: str = "fast",
    min_chars: int = 120,
    fraction: float = 0.35,
    seed: int = 42,
    model: str = DEFAULT_ALBEDO_MODEL,
    workers: int = 8,
    reasoning_effort: str = "low",
    timeout_s: float = 60.0,
) -> tuple[list[Episode], dict[str, Any]]:
    """Inject strictly-causal Turn-0 speculative thinking across a list of episodes."""
    if mode not in ("fast", "albedo"):
        raise ValueError(f"unsupported mode: {mode!r}")

    eligible_items: list[tuple[int, Episode, Span, str]] = []
    for idx, ep in enumerate(episodes):
        ok, u0, text = _is_eligible(ep, min_chars=min_chars)
        if ok and u0 is not None:
            # STRICT CAUSALITY BOUNDARY: slice prefix here and discard the rest.
            prefix = text[: int(len(text) * fraction)]
            eligible_items.append((idx, ep, u0, prefix))

    thoughts_by_idx: dict[int, str] = {}
    fallback_count = 0

    if mode == "fast":
        for idx, ep, _u0, prefix in eligible_items:
            thoughts_by_idx[idx] = generate_fast_thought(prefix, episode_id=ep.id, seed=seed)
    else:
        base_url, token = _load_albedo_proxy()

        def _worker(item: tuple[int, Episode, Span, str]) -> tuple[int, str, bool]:
            idx, ep, _u0, prefix = item
            try:
                thought = generate_albedo_thought(
                    prefix=prefix,
                    system_context=ep.system_context,
                    base_url=base_url,
                    token=token,
                    model=model,
                    reasoning_effort=reasoning_effort,
                    timeout_s=timeout_s,
                )
                if thought:
                    return idx, thought, False
            except Exception as exc:
                print(
                    f"[warn] albedo failed for {ep.id} ({exc}); falling back to fast mode",
                    file=sys.stderr,
                )
            return idx, generate_fast_thought(prefix, episode_id=ep.id, seed=seed), True

        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            for idx, thought, used_fb in pool.map(_worker, eligible_items):
                thoughts_by_idx[idx] = thought
                if used_fb:
                    fallback_count += 1

    out_episodes = list(episodes)
    injected_ids: list[str] = []
    for idx, ep, u0, _prefix in eligible_items:
        thought = thoughts_by_idx[idx]
        out_episodes[idx] = inject_turn0_thought(ep, u0=u0, thought=thought, fraction=fraction)
        injected_ids.append(ep.id)

    summary = {
        "total": len(episodes),
        "injected": len(injected_ids),
        "skipped": len(episodes) - len(injected_ids),
        "mode": mode,
        "min_chars": min_chars,
        "fraction": fraction,
        "albedo_fallbacks": fallback_count,
    }
    return out_episodes, summary


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Inject strictly-causal Turn-0 speculative thinking (th0_spec) into IR episodes."
    )
    ap.add_argument("--in", dest="in_path", required=True, help="Input IR JSONL path")
    ap.add_argument("--out", dest="out_path", required=True, help="Output IR JSONL path")
    ap.add_argument(
        "--mode",
        choices=("fast", "albedo"),
        default="fast",
        help="Thought generation mode (default: fast)",
    )
    ap.add_argument(
        "--min-chars",
        type=int,
        default=120,
        help="Minimum character length of first user_input span u0 (default: 120)",
    )
    ap.add_argument(
        "--fraction",
        type=float,
        default=0.35,
        help="Strictly-causal prefix fraction of u0 (default: 0.35)",
    )
    ap.add_argument("--seed", type=int, default=42, help="Deterministic seed for fast mode")
    ap.add_argument(
        "--model",
        default=DEFAULT_ALBEDO_MODEL,
        help=f"Albedo model for --mode albedo (default: {DEFAULT_ALBEDO_MODEL})",
    )
    ap.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Concurrent worker threads for --mode albedo (default: 8)",
    )
    ap.add_argument(
        "--reasoning-effort",
        default="low",
        help="Reasoning effort for --mode albedo (default: low)",
    )
    ap.add_argument(
        "--timeout",
        type=float,
        default=60.0,
        help="Per-request timeout in seconds for --mode albedo (default: 60.0)",
    )
    ap.add_argument(
        "--verify-render",
        action="store_true",
        help="Render all output episodes with continuous + dual_silence and verify causality",
    )
    args = ap.parse_args()

    episodes = read_episodes_jsonl(args.in_path)
    out_episodes, summary = process_episodes(
        episodes,
        mode=args.mode,
        min_chars=args.min_chars,
        fraction=args.fraction,
        seed=args.seed,
        model=args.model,
        workers=args.workers,
        reasoning_effort=args.reasoning_effort,
        timeout_s=args.timeout,
    )
    write_episodes_jsonl(args.out_path, out_episodes)
    print(json.dumps(summary, indent=2))

    if args.verify_render:
        from render import NativeInksprenTokenizer, render_episode

        errors = 0
        with NativeInksprenTokenizer() as tok:
            for ep in out_episodes:
                try:
                    # 1. Verify model-agnostic IR causality (heuristic lengths) before
                    #    render_episode mutates ticks in-place with exact tokenizer lengths.
                    rep = verify_causality(ep)
                    if not rep.ok:
                        errors += 1
                        print(f"[FAIL] verify_causality {ep.id}: {rep.violations[:3]}", file=sys.stderr)
                        continue
                    # 2. Verify exact tokenized render + internal verify_causality.
                    render_episode(ep, tok, delimiter_mode="continuous", dual_silence=True)
                except Exception as exc:
                    errors += 1
                    print(f"[FAIL] render_episode {ep.id}: {exc}", file=sys.stderr)
        print(f"Render + causality verification: {len(out_episodes) - errors}/{len(out_episodes)} passed (errors={errors})")
        if errors:
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Model-agnostic IR -> tokenized 7-channel tick-schedule renderer.

Uses inkspren-core's native Rust GGUF tokenizer (`tokenize_batch`) by default
for zero-mismatch, blazing-fast tokenization, while keeping all model-specific
magic tokens and channel framing isolated in swappable `ModelProfile` configs.
"""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from causality import schedule_asap, verify_causality
from schema import CHANNELS, INPUT_CHANNELS, OUTPUT_CHANNELS, Dependency, Episode, Span

DEFAULT_GGUF = Path(
    "/home/orual/.cache/erisinky/23c938b028945d4b0fa9f71fb603b5cd1a683e71/Inkling-2-Mini-Q4_K_M.gguf"
)
DEFAULT_TOKENIZE_BIN = Path(
    "/home/orual/Projects/erisinky/target/release/examples/tokenize_batch"
)


class TokenizerBackend(Protocol):
    def encode(self, text: str, parse_special: bool = True) -> list[int]: ...
    def close(self) -> None: ...


class NativeInksprenTokenizer:
    """Persistent subprocess wrapper around inkspren-core's native GGUF tokenizer."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_GGUF,
        bin_path: str | Path = DEFAULT_TOKENIZE_BIN,
    ) -> None:
        self.model_path = Path(model_path)
        self.bin_path = Path(bin_path)
        if not self.bin_path.exists():
            raise FileNotFoundError(
                f"native tokenizer binary not found at {self.bin_path}; "
                "build it with: cargo build --release -p inkspren-core --example tokenize_batch"
            )
        if not self.model_path.exists():
            raise FileNotFoundError(f"GGUF model not found at {self.model_path}")
        self._proc = subprocess.Popen(
            [str(self.bin_path), str(self.model_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def encode(self, text: str, parse_special: bool = True) -> list[int]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"text": text, "parse_special": parse_special}, ensure_ascii=False)
        self._proc.stdin.write(req + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            rc = self._proc.poll()
            raise RuntimeError(f"tokenize_batch exited unexpectedly (rc={rc})")
        return json.loads(line)["ids"]

    def decode_pieces(self, ids: list[int]) -> list[str]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        req = json.dumps({"decode_ids": ids})
        self._proc.stdin.write(req + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            rc = self._proc.poll()
            raise RuntimeError(f"tokenize_batch exited unexpectedly (rc={rc})")
        return json.loads(line)["pieces"]

    def close(self) -> None:
        if self._proc.poll() is None:
            if self._proc.stdin:
                self._proc.stdin.close()
            self._proc.wait(timeout=5)

    def __enter__(self) -> NativeInksprenTokenizer:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


@dataclass(frozen=True)
class ModelProfile:
    """Swappable model-specific framing & special token configuration."""

    name: str
    vocab_size: int
    silence_id: int
    eom_id: int
    peer_id: int
    tool_id: int
    short_silence_id: int = 200_011
    native_framing: bool = True
    # Framing strings (can be swapped for any other model's protocol tokens).
    system_prefix: str = "<|message_system|><|content_text|>"
    user_prefix: str = "<|message_user|><|content_text|>"
    peer_in_prefix: str = "<|message_user|><|content_text|>[Peer Agent]: "
    tool_in_template: str = "<|message_tool|>{name}<|content_text|>{content}"
    tool_err_template: str = "<|message_tool|>{name}<|content_tool_error|>{content}"
    thinking_prefix: str = "<|content_thinking|>"
    user_out_prefix: str = "<|content_text|>"
    peer_out_prefix: str = "<|unused_200009|>"
    tool_call_prefix: str = "<|content_invoke_tool_json|>"
    eom_token_str: str = "<|end_message|>"


INKLING_NATIVE = ModelProfile(
    name="inkling-2-mini-native",
    vocab_size=200_058,
    silence_id=200_007,
    eom_id=200_010,
    peer_id=200_009,
    tool_id=200_049,
    native_framing=True,
)

INKLING_STOCK = ModelProfile(
    name="inkling-2-mini-stock",
    vocab_size=200_058,
    silence_id=200_007,
    eom_id=200_010,
    peer_id=200_009,
    tool_id=200_049,
    native_framing=False,
    user_prefix="",
    peer_in_prefix="",
    tool_in_template="{name}: {content}",
    tool_err_template="{name} [error]: {content}",
    thinking_prefix="",
    user_out_prefix="",
    peer_out_prefix="",
    tool_call_prefix="",
    eom_token_str="<|end_message|>",
)


def format_span_text(
    span: Span,
    profile: ModelProfile,
    *,
    is_channel_first: bool = True,
    prev_ended_with_eom: bool = True,
    delimiter_mode: str = "continuous",
) -> tuple[str, bool]:
    """Render a model-agnostic Span into (framed_text, append_eom).

    ``delimiter_mode`` controls how opening headers & ``<|end_message|>`` are
    placed across silence gaps:
      - ``"continuous"`` (default):
          * Prose output streams (``thinking``, ``user_output``) open their
            header ONCE at channel start and rely on silence for natural pauses
            (no ``<|end_message|>`` spam).
          * Parser-delimited channels (``tool_calls``, ``tool_input``,
            ``agent_msg_output``, ``agent_msg_input``, ``user_input``) keep
            their structural delimiters.
      - ``"per_turn"``:
          * Open header only when starting after an EOM (not on ``eom=False``
            continuation chunks); emit EOM only when ``span.eom`` is True.
      - ``"bookend_silence"``:
          * Bookend every non-silent utterance with its opening header and
            ``<|end_message|>``.
    """
    if delimiter_mode not in ("continuous", "per_turn", "bookend_silence"):
        raise ValueError(f"unknown delimiter_mode: {delimiter_mode!r}")

    ch = span.channel
    c = span.content

    if ch == "system_input":
        body = c if isinstance(c, str) else str(c.get("text", c))
        if delimiter_mode == "continuous":
            prefix = profile.system_prefix if is_channel_first else "\n"
            return f"{prefix}{body}", False
        open_hdr = is_channel_first or prev_ended_with_eom or delimiter_mode == "bookend_silence"
        prefix = profile.system_prefix if open_hdr else ""
        append_eom = True if delimiter_mode == "bookend_silence" else span.eom
        return f"{prefix}{body}", append_eom

    if ch == "user_input":
        body = c if isinstance(c, str) else str(c.get("text", c))
        if delimiter_mode == "continuous":
            prefix = profile.user_prefix if is_channel_first else ""
            return f"{prefix}{body}", False
        open_hdr = is_channel_first or prev_ended_with_eom or delimiter_mode == "bookend_silence"
        prefix = profile.user_prefix if open_hdr else ""
        append_eom = True if delimiter_mode == "bookend_silence" else span.eom
        return f"{prefix}{body}", append_eom

    if ch == "agent_msg_input":
        append_eom = True if delimiter_mode == "bookend_silence" else span.eom
        if isinstance(c, dict):
            peer = c.get("peer")
            body = str(c.get("text", ""))
            if peer and profile.native_framing:
                return f"<|message_user|><|content_text|>[Peer {peer}]: {body}", append_eom
            return f"{profile.peer_in_prefix}{body}", append_eom
        return f"{profile.peer_in_prefix}{c}", append_eom

    if ch == "tool_input":
        append_eom = True if delimiter_mode == "bookend_silence" else span.eom
        if isinstance(c, dict):
            name = str(c.get("name") or "tool")
            body = str(c.get("content", ""))
            is_err = bool(c.get("is_error", False))
            tmpl = profile.tool_err_template if is_err else profile.tool_in_template
            return tmpl.format(name=name, content=body), append_eom
        return profile.tool_in_template.format(name="tool", content=str(c)), append_eom

    if ch == "thinking":
        body = c if isinstance(c, str) else str(c.get("text", c))
        if delimiter_mode == "continuous":
            # Stream header <|content_thinking|> is opened once at tick 0.
            prefix = "" if is_channel_first else " "
            return f"{prefix}{body}", False
        if delimiter_mode == "per_turn":
            prefix = profile.thinking_prefix if (is_channel_first or prev_ended_with_eom) else " "
            return f"{prefix}{body}", span.eom
        # bookend_silence
        return f"{profile.thinking_prefix}{body}", True

    if ch == "user_output":
        body = c if isinstance(c, str) else str(c.get("text", c))
        if delimiter_mode == "continuous":
            # Stream header <|content_text|> is opened once at tick 0.
            prefix = "" if is_channel_first else "\n"
            return f"{prefix}{body}", False
        if delimiter_mode == "per_turn":
            prefix = profile.user_out_prefix if (is_channel_first or prev_ended_with_eom) else "\n"
            return f"{prefix}{body}", span.eom
        # bookend_silence
        return f"{profile.user_out_prefix}{body}", True

    if ch == "agent_msg_output":
        append_eom = True if delimiter_mode == "bookend_silence" else span.eom
        if isinstance(c, dict):
            peer = c.get("peer")
            body = str(c.get("text", ""))
            prefix = f"{profile.peer_out_prefix}[to {peer}] " if peer else profile.peer_out_prefix
            return f"{prefix}{body}", append_eom
        return f"{profile.peer_out_prefix}{c}", append_eom

    if ch == "tool_calls":
        if isinstance(c, dict):
            payload = {"name": c.get("name", ""), "arguments": c.get("arguments", {})}
            body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        else:
            body = str(c)
        # Parser always needs the tool_call boundary.
        return f"{profile.tool_call_prefix}{body}", True

    raise ValueError(f"unsupported channel: {ch!r}")


def tokenize_episode_spans(
    episode: Episode,
    tokenizer: TokenizerBackend,
    profile: ModelProfile = INKLING_NATIVE,
    *,
    delimiter_mode: str = "continuous",
) -> dict[str, list[int]]:
    """Tokenize every span in an episode using the exact native tokenizer."""
    tokens_by_id: dict[str, list[int]] = {}
    seen_ch: set[str] = set()
    prev_eom: dict[str, bool] = {}

    for span in episode.spans:
        is_first = span.channel not in seen_ch
        last_ended = prev_eom.get(span.channel, True)
        text, append_eom = format_span_text(
            span,
            profile,
            is_channel_first=is_first,
            prev_ended_with_eom=last_ended,
            delimiter_mode=delimiter_mode,
        )
        ids = tokenizer.encode(text, parse_special=True)
        if append_eom:
            ids.append(profile.eom_id)
        if not ids:
            ids = [profile.eom_id]
        tokens_by_id[span.id] = ids
        seen_ch.add(span.channel)
        prev_eom[span.channel] = append_eom
    return tokens_by_id


def _has_pre_user_thinking(spans: list[Span]) -> bool:
    """Return True if an existing thinking span already starts before all user_input spans."""
    thinking_spans = [s for s in spans if s.channel == "thinking"]
    if not thinking_spans:
        return False
    user_spans = [s for s in spans if s.channel == "user_input"]
    if not user_spans:
        return any(not s.depends_on for s in thinking_spans)
    u_starts = [s.start_tick for s in user_spans if s.start_tick is not None]
    t_starts = [s.start_tick for s in thinking_spans if s.start_tick is not None]
    if u_starts and t_starts:
        return min(t_starts) < min(u_starts)
    return any(not s.depends_on for s in thinking_spans)


def render_episode(
    episode: Episode,
    tokenizer: TokenizerBackend,
    profile: ModelProfile = INKLING_NATIVE,
    *,
    reschedule: bool = True,
    tool_latency: int = 2,
    peer_latency: int = 3,
    silence_keep_prob: float = 0.25,
    delimiter_mode: str = "continuous",
    dual_silence: bool = False,
    short_silence_ticks: int = 1,
    allow_eom_overlap: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Render an IR Episode into a verified 8-channel teacher-forced tick dict.

    If ``episode.system_context`` is non-empty, it is injected on privileged
    ``ch7`` (``system_input``) starting at tick 0 before all root spans.
    If ``episode.source_meta["system_think"]`` is also non-empty and no existing
    ``thinking`` span already precedes ``user_input``, an early-start orientation
    thought ``__sys_think__`` is injected on ``thinking`` depending on
    ``__system__`` via ``after_fraction(0.65)`` without delaying ``user_input``.
    """
    work_ep = episode
    sys_ctx = (episode.system_context or "").strip()
    if sys_ctx and not any(s.channel == "system_input" for s in episode.spans):
        sys_id = "__system__"
        sys_span = Span(
            id=sys_id,
            channel="system_input",
            kind="text",
            content=sys_ctx,
            eom=True,
            depends_on=[],
        )
        new_spans: list[Span] = [sys_span]
        sys_think = str((episode.source_meta or {}).get("system_think") or "").strip()
        sys_think_id = "__sys_think__"
        inject_sys_think = (
            bool(sys_think)
            and not any(s.id == sys_think_id for s in episode.spans)
            and not _has_pre_user_thinking(episode.spans)
        )
        if inject_sys_think:
            new_spans.append(
                Span(
                    id=sys_think_id,
                    channel="thinking",
                    kind="thinking",
                    content=sys_think,
                    eom=False,
                    depends_on=[
                        Dependency(span_id=sys_id, mode="after_fraction", fraction=0.65)
                    ],
                )
            )
        linked_first_thinking = False
        for s in episode.spans:
            deps = list(s.depends_on)
            if not deps:
                deps.append(Dependency(span_id=sys_id, mode="after_end", offset=0))
            if inject_sys_think and not linked_first_thinking and s.channel == "thinking":
                deps.append(Dependency(span_id=sys_think_id, mode="after_end", offset=0))
                linked_first_thinking = True
            new_spans.append(
                Span(
                    id=s.id,
                    channel=s.channel,
                    kind=s.kind,
                    content=s.content,
                    eom=s.eom,
                    depends_on=deps,
                    start_tick=None,
                    end_tick=None,
                    tags=list(s.tags),
                )
            )
        work_ep = Episode(
            id=episode.id,
            source=episode.source,
            spans=new_spans,
            system_context=episode.system_context,
            source_meta=episode.source_meta,
            causality_verified=False,
            schema_version=episode.schema_version,
        )

    toks = tokenize_episode_spans(
        work_ep, tokenizer, profile, delimiter_mode=delimiter_mode
    )
    lengths = {sid: len(ids) for sid, ids in toks.items()}

    # Only overlap the final token when spans actually end with <EOM> (per_turn / bookend_silence).
    eff_eom_overlap = allow_eom_overlap and (delimiter_mode != "continuous")
    if reschedule or work_ep is not episode:
        schedule_asap(
            work_ep,
            token_lengths=lengths,
            tool_latency=tool_latency,
            peer_latency=peer_latency,
            allow_eom_overlap=eff_eom_overlap,
        )

    report = verify_causality(
        work_ep, token_lengths=lengths, allow_eom_overlap=eff_eom_overlap
    )
    if not report.ok:
        msgs = "; ".join(f"{v.code}({v.span_id}): {v.message}" for v in report.violations[:5])
        raise ValueError(f"render_episode causality check failed for {work_ep.id}: {msgs}")

    total_ticks = report.stats.total_ticks
    n_in = len(INPUT_CHANNELS)
    n_out = len(OUTPUT_CHANNELS)
    # Build dense [total_ticks][8] grid; inputs use None for silence, outputs use silence_id.
    in_grid: list[list[int | None]] = [[None] * n_in for _ in range(total_ticks)]
    out_grid: list[list[int]] = [
        [profile.silence_id] * n_out for _ in range(total_ticks)
    ]

    # In continuous native mode, open the prose output streams (thinking &
    # user_output) once at t=0 so the streams stay open across silence pauses.
    if delimiter_mode == "continuous" and profile.native_framing and total_ticks > 0:
        if profile.thinking_prefix:
            th_hdr = tokenizer.encode(profile.thinking_prefix, parse_special=True)
            if th_hdr:
                out_grid[0][0] = th_hdr[0]
        if profile.user_out_prefix:
            uo_hdr = tokenizer.encode(profile.user_out_prefix, parse_special=True)
            if uo_hdr:
                out_grid[0][1] = uo_hdr[0]

    for span in work_ep.spans:
        assert span.start_tick is not None
        ids = toks[span.id]
        if span.is_input:
            ch_idx = INPUT_CHANNELS.index(span.channel)
            for offset, tid in enumerate(ids):
                in_grid[span.start_tick + offset][ch_idx] = tid
        else:
            ch_idx = OUTPUT_CHANNELS.index(span.channel)
            for offset, tid in enumerate(ids):
                out_grid[span.start_tick + offset][ch_idx] = tid

    # Optional dual-silence VAD encoding:
    # - Long/steady-state silence (before first content, during system prompt, or past
    #   `short_silence_ticks`) stays `silence_id` (200007, sparse on inputs).
    # - The first `short_silence_ticks` of any gap right after active speech on `user_input`
    #   (ch0) or prose outputs (`thinking` ch3, `user_output` ch4) becomes `short_silence_id`
    #   (200011, enters KV so the model sees an ambiguous pause without needing oracle <EOM>).
    if dual_silence and short_silence_ticks > 0 and total_ticks > 1:
        sh_id = profile.short_silence_id
        # user_input (inputs[0])
        u_idx = INPUT_CHANNELS.index("user_input")
        seen_u = False
        gap_u = 0
        for t in range(total_ticks):
            v = in_grid[t][u_idx]
            if v is not None and v != profile.silence_id:
                seen_u = True
                gap_u = 0
            elif seen_u:
                if gap_u < short_silence_ticks:
                    in_grid[t][u_idx] = sh_id
                gap_u += 1
        # thinking (outputs[0]) and user_output (outputs[1]) — ignore tick-0 opening header
        for o_idx in (0, 1):
            seen_o = False
            gap_o = 0
            for t in range(total_ticks):
                v = out_grid[t][o_idx]
                if t > 0 and v != profile.silence_id:
                    seen_o = True
                    gap_o = 0
                elif seen_o and v == profile.silence_id:
                    if gap_o < short_silence_ticks:
                        out_grid[t][o_idx] = sh_id
                    gap_o += 1

    # Supervision mask:
    # - Always supervise every non-silent output token.
    # - Always supervise silence transitions (the first silence tick right after a
    #   non-silent token, and the silence tick right before a non-silent token) so
    #   the model learns crisp start/stop timing.
    # - Subsample steady-state silence at ``silence_keep_prob``.
    rng = random.Random(f"{seed}:{episode.id}")
    ticks_out: list[dict[str, Any]] = []
    non_silent_keys = 0
    prev_out = [profile.silence_id] * 4

    for t in range(total_ticks):
        inputs = in_grid[t]
        teacher = out_grid[t]
        next_out = out_grid[t + 1] if t + 1 < total_ticks else [profile.silence_id] * 4

        # Count non-silent keys appended to KV cache on tick t (inputs + feedback).
        non_silent_keys += sum(1 for x in inputs if x is not None and x != profile.silence_id)
        non_silent_keys += sum(1 for x in prev_out if x != profile.silence_id)

        supervised: list[bool] = []
        for c in range(4):
            tok = teacher[c]
            if tok != profile.silence_id:
                supervised.append(True)
            elif prev_out[c] != profile.silence_id or next_out[c] != profile.silence_id:
                supervised.append(True)
            else:
                supervised.append(rng.random() < silence_keep_prob)

        ticks_out.append(
            {
                "inputs": inputs,
                "teacher": teacher,
                "supervised": supervised,
            }
        )
        prev_out = teacher

    return {
        "id": episode.id,
        "source": episode.source,
        "profile": profile.name,
        "delimiter_mode": delimiter_mode,
        "dual_silence": dual_silence,
        "short_silence_ticks": short_silence_ticks if dual_silence else 0,
        "num_ticks": total_ticks,
        "num_non_silent_keys": non_silent_keys,
        "stats": {
            "active_output_ticks": report.stats.active_output_ticks,
            "multi_output_ticks": report.stats.multi_output_ticks,
            "talk_while_work_ticks": report.stats.talk_while_work_ticks,
            "think_while_talk_ticks": report.stats.think_while_talk_ticks,
            "parallel_tool_ticks": report.stats.parallel_tool_ticks,
            "output_density": round(report.stats.output_density, 4),
        },
        "ticks": ticks_out,
    }

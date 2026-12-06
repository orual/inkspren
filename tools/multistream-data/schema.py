"""Model-agnostic 7-channel multi-stream causal event IR.

Episodes are stored in a structured, human-readable JSONL format with zero
model-specific token IDs or magic strings baked in. A pluggable renderer
(see ``render.py``) maps these episodes to any target model's tokenizer,
special tokens, and tool-call framing (starting with Inkling 2 Mini / IMSA).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal

# Canonical 8-channel layout: preserves legacy 0..6 indices and appends privileged
# system_input at channel 7 (inputs[3]).
INPUT_CHANNELS = ("user_input", "agent_msg_input", "tool_input", "system_input")
OUTPUT_CHANNELS = ("thinking", "user_output", "agent_msg_output", "tool_calls")
CHANNELS = (
    "user_input",
    "agent_msg_input",
    "tool_input",
    "thinking",
    "user_output",
    "agent_msg_output",
    "tool_calls",
    "system_input",
)
CHANNEL_TO_INDEX = {name: i for i, name in enumerate(CHANNELS)}

ChannelName = Literal[
    "user_input",
    "agent_msg_input",
    "tool_input",
    "thinking",
    "user_output",
    "agent_msg_output",
    "tool_calls",
    "system_input",
]
SpanKind = Literal["text", "thinking", "tool_call", "tool_result", "peer_msg"]
DepMode = Literal["after_end", "after_start", "after_fraction"]

SCHEMA_VERSION = 1


@dataclass
class Dependency:
    """Causal prerequisite edge: this span cannot start before ``span_id``."""

    span_id: str
    mode: DepMode = "after_end"
    # Minimum extra ticks beyond the engine's mandatory 1-tick cross-channel lag
    # (for after_end) or offset ticks from dep.start_tick (for after_start).
    offset: int = 0
    # Used only when mode == "after_fraction" (0.0 < fraction <= 1.0).
    fraction: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"span_id": self.span_id, "mode": self.mode}
        if self.offset:
            d["offset"] = self.offset
        if self.mode == "after_fraction":
            d["fraction"] = self.fraction
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Dependency:
        if isinstance(data, str):
            return cls(span_id=data)
        return cls(
            span_id=str(data["span_id"]),
            mode=data.get("mode", "after_end"),
            offset=int(data.get("offset", 0)),
            fraction=float(data.get("fraction", 1.0)),
        )


@dataclass
class Span:
    """A contiguous utterance, thought chunk, tool call, tool result, or peer msg."""

    id: str
    channel: ChannelName
    kind: SpanKind
    # - text / thinking / peer_msg: str (or {"text": str, "peer": str})
    # - tool_call: {"name": str, "arguments": dict | str, "call_id": str | None}
    # - tool_result: {"name": str, "call_id": str | None, "content": str, "is_error": bool}
    content: str | dict[str, Any]
    eom: bool = True
    depends_on: list[Dependency] = field(default_factory=list)
    start_tick: int | None = None
    end_tick: int | None = None
    tags: list[str] = field(default_factory=list)

    @property
    def is_input(self) -> bool:
        return self.channel in INPUT_CHANNELS

    @property
    def is_output(self) -> bool:
        return self.channel in OUTPUT_CHANNELS

    @property
    def channel_index(self) -> int:
        return CHANNEL_TO_INDEX[self.channel]

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "channel": self.channel,
            "kind": self.kind,
            "content": self.content,
            "eom": self.eom,
            "depends_on": [dep.to_dict() for dep in self.depends_on],
        }
        if self.start_tick is not None:
            d["start_tick"] = self.start_tick
        if self.end_tick is not None:
            d["end_tick"] = self.end_tick
        if self.tags:
            d["tags"] = list(self.tags)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Span:
        ch = data["channel"]
        if ch not in CHANNEL_TO_INDEX:
            raise ValueError(f"unknown channel: {ch!r}")
        return cls(
            id=str(data["id"]),
            channel=ch,
            kind=data["kind"],
            content=data["content"],
            eom=bool(data.get("eom", True)),
            depends_on=[Dependency.from_dict(x) for x in data.get("depends_on", [])],
            start_tick=data.get("start_tick"),
            end_tick=data.get("end_tick"),
            tags=list(data.get("tags", [])),
        )


@dataclass
class Episode:
    """A single multi-stream training episode in model-agnostic IR."""

    id: str
    source: str
    spans: list[Span]
    system_context: str | None = None
    source_meta: dict[str, Any] = field(default_factory=dict)
    causality_verified: bool = False
    schema_version: int = SCHEMA_VERSION

    def span_map(self) -> dict[str, Span]:
        out: dict[str, Span] = {}
        for s in self.spans:
            if s.id in out:
                raise ValueError(f"episode {self.id}: duplicate span id {s.id!r}")
            out[s.id] = s
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "id": self.id,
            "source": self.source,
            "system_context": self.system_context,
            "source_meta": self.source_meta,
            "causality_verified": self.causality_verified,
            "spans": [s.to_dict() for s in self.spans],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Episode:
        return cls(
            id=str(data["id"]),
            source=str(data.get("source", "unknown")),
            spans=[Span.from_dict(s) for s in data["spans"]],
            system_context=data.get("system_context"),
            source_meta=dict(data.get("source_meta", {})),
            causality_verified=bool(data.get("causality_verified", False)),
            schema_version=int(data.get("schema_version", SCHEMA_VERSION)),
        )


def write_episodes_jsonl(path: str | Path, episodes: Iterable[Episode]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for ep in episodes:
            f.write(json.dumps(ep.to_dict(), ensure_ascii=False) + "\n")
            count += 1
    return count


def read_episodes_jsonl(path: str | Path) -> list[Episode]:
    episodes: list[Episode] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            episodes.append(Episode.from_dict(json.loads(line)))
    return episodes

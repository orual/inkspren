"""Privacy and secret scrubber for local Polytoken / agent traces."""

from __future__ import annotations

import re
from typing import Any

# Order matters: more specific token/key patterns before generic paths/emails.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    # Private keys / PEM blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]+ PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]+ PRIVATE KEY-----"
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # Common API keys & tokens (OpenAI, Anthropic, GitHub, HuggingFace, AWS, Slack, Google)
    (re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_\-]{20,}\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"), "[REDACTED_GH_TOKEN]"),
    (re.compile(r"\bhf_[A-Za-z0-9]{20,}\b"), "[REDACTED_HF_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"), "[REDACTED_SLACK_TOKEN]"),
    (re.compile(r"\bAIza[0-9A-Za-z\-_]{35}\b"), "[REDACTED_GCP_KEY]"),
    # Bearer tokens & JWTs
    (
        re.compile(r"(?i)(authorization\s*[:=]\s*bearer\s+)[A-Za-z0-9._\-+/=]{16,}"),
        r"\1[REDACTED_TOKEN]",
    ),
    (
        re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\b"),
        "[REDACTED_JWT]",
    ),
    # Generic env/config secret assignments (KEY=... / TOKEN=... / PASSWORD=...)
    (
        re.compile(
            r'(?i)\b([A-Z0-9_]*(?:API_KEY|SECRET|TOKEN|PASSWORD|PASSWD|AUTH_KEY)[A-Z0-9_]*)\s*([=:])\s*["\']?([A-Za-z0-9._\-+/=]{12,})["\']?'
        ),
        r"\1\2[REDACTED]",
    ),
    # Local home paths & username
    (re.compile(r"/home/orual\b"), "/home/user"),
    (re.compile(r"/Users/orual\b"), "/Users/user"),
    (re.compile(r"/run/media/orual\b"), "/run/media/user"),
    # Emails (avoid redacting obvious git/noreply/example placeholders)
    (
        re.compile(r"\b[A-Za-z0-9._%+\-]+@(?!example\.com\b|localhost\b)[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
]


def scrub_text(text: str) -> str:
    if not text:
        return text
    out = text
    for pat, repl in _PATTERNS:
        out = pat.sub(repl, out)
    return out


def scrub_value(val: Any) -> Any:
    if isinstance(val, str):
        return scrub_text(val)
    if isinstance(val, list):
        return [scrub_value(x) for x in val]
    if isinstance(val, dict):
        return {k: scrub_value(v) for k, v in val.items()}
    return val

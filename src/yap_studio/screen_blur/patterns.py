"""Shared secret patterns and normalized match hashing."""

from __future__ import annotations

import hashlib
import re

ASSIGNMENT = re.compile(
    r"\b(?:bearer\s+\S+|(?:api[ _-]?key|token|secret|password)"
    r"[\"']?\s*[:=]\s*[\"']?[^\s,;\"'}]+)",
    re.I,
)
PREFIXED = re.compile(
    r"\b(?:sk[-_]|gh[pousr]_|github_pat_|xox[baprs]-|AKIA)[\w-]+",
    re.I,
)
LONG_TOKEN = re.compile(
    r"(?<![\w/+.-])[a-z0-9_/+.-]{32,}={0,2}(?![\w/+.-])",
    re.I,
)
PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----",
    re.I,
)
CREDENTIAL_URL = re.compile(
    r"\b[a-z][a-z0-9+.-]*://[^\s/?#:@<>\"']*:[^\s/?#@<>\"']+@",
    re.I,
)

# Screen text frequently shows prefixed env vars such as DB_PASSWORD= or OPENAI_API_KEY=.
_SCREEN_ASSIGNMENT = re.compile(
    r"\b(?:bearer\s+\S+|(?:\w+_)?(?:api[ _-]?key|token|secret|password)"
    r"[\"']?\s*[:=]\s*[\"']?[^\s,;\"'}]+)",
    re.I,
)

SCREEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("assignment", _SCREEN_ASSIGNMENT),
    ("key", PREFIXED),
    ("long_token", LONG_TOKEN),
    ("private_key", PRIVATE_KEY),
    ("credential_url", CREDENTIAL_URL),
)


def find_secrets(text: str) -> list[tuple[str, int, int]]:
    """Return (kind, start, end) spans for secret-like matches in on-screen text."""
    matches: list[tuple[str, int, int]] = []
    for kind, pattern in SCREEN_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if kind == "long_token":
                value = match[0]
                if "/" in value or "." in value:
                    continue
                if (start > 0 and text[start - 1] == "@") or (
                    end < len(text) and text[end] == "@"
                ):
                    continue
            matches.append((kind, start, end))
    return matches


def text_sha256(text: str) -> str:
    """Return the hex SHA-256 of text after casefolding and removing all whitespace."""
    normalized = "".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

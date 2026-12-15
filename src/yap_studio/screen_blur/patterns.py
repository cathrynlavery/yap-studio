"""Shared secret patterns and normalized match hashing."""

from __future__ import annotations

import hashlib
import math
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
JWT = re.compile(
    r"(?<![A-Za-z0-9_.-])eyJ[A-Za-z0-9_-]{5,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}"
    r"(?![A-Za-z0-9_-]|\.[A-Za-z0-9_-])"
)

# Screen text frequently shows prefixed env vars such as DB_PASSWORD= or OPENAI_API_KEY=.
_SCREEN_ASSIGNMENT = re.compile(
    r"\b(?:bearer\s+\S+|(?:\w+_)?(?:api[ _-]?key|token|secret|password)"
    r"[\"']?\s*[:=]\s*[\"']?[^\s,;\"'}]+)",
    re.I,
)
_SCREEN_LONG_TOKEN = re.compile(
    r"(?<![\w/+.-])(?:[a-z0-9_/+.-]{32,}={0,2}|(?=[a-z0-9/+]*[+/])[a-z0-9/+]{30,}={1,2})"
    r"(?![\w/+.-])",
    re.I,
)
_BASE64_TOKEN = re.compile(r"^[A-Za-z0-9+/]+={0,2}$")
_EDGE_TOKEN_RUN = re.compile(r"[A-Za-z0-9_+/=-]{16,}")
_WORD_SEGMENT = re.compile(
    r"^(?:[a-z]+|[A-Z]+|[0-9]+|"
    r"[A-Z][a-z]{2,}(?:[A-Z][a-z]{2,})*[A-Z]*[0-9]*|"
    r"[a-z]{2,}(?:[A-Z][a-z]{2,})+[A-Z]*[0-9]*|"
    r"(?:[a-z]+|[A-Z][a-z]+|[A-Z]+)[0-9]+)$"
)
_TOKEN_DELIMS = frozenset("\"'<>()[]{},;")

SCREEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("assignment", _SCREEN_ASSIGNMENT),
    ("key", PREFIXED),
    ("jwt", JWT),
    ("long_token", _SCREEN_LONG_TOKEN),
    ("private_key", PRIVATE_KEY),
    ("credential_url", CREDENTIAL_URL),
)


def _shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts: dict[str, int] = {}
    for ch in value:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _surrounding_token_span(text: str, start: int, end: int) -> tuple[int, int]:
    left = start
    while left > 0 and not text[left - 1].isspace() and text[left - 1] not in _TOKEN_DELIMS:
        left -= 1
    right = end
    limit = len(text)
    while right < limit and not text[right].isspace() and text[right] not in _TOKEN_DELIMS:
        right += 1
    return left, right


def _is_path_like(value: str) -> bool:
    if "/" in value:
        parts = [part for part in value.split("/") if part]
        if not parts:
            return True
        words = sum(1 for part in parts if _WORD_SEGMENT.fullmatch(part))
        if value.startswith("/") and words >= max(1, len(parts) - 1):
            return True
        if len(parts) >= 2 and words == len(parts):
            return True
        if len(parts) >= 3 and words >= len(parts) - 1:
            return True
    if "+" in value and "/" not in value:
        parts = [part for part in value.split("+") if part]
        if len(parts) >= 3:
            words = sum(1 for part in parts if _WORD_SEGMENT.fullmatch(part))
            if words >= len(parts) - 1:
                return True
    return False


def _is_high_entropy_base64(value: str) -> bool:
    if len(value) < 32 or _BASE64_TOKEN.fullmatch(value) is None:
        return False
    if not (
        any("A" <= ch <= "Z" for ch in value)
        and any("a" <= ch <= "z" for ch in value)
        and any("0" <= ch <= "9" for ch in value)
    ):
        return False
    if _is_path_like(value):
        return False
    return _shannon_entropy(value) >= 4.0


def find_secrets(text: str) -> list[tuple[str, int, int]]:
    """Return (kind, start, end) spans for secret-like matches in on-screen text."""
    matches: list[tuple[str, int, int]] = []
    for kind, pattern in SCREEN_PATTERNS:
        for match in pattern.finditer(text):
            start, end = match.span()
            if kind == "long_token":
                value = match[0]
                if len(value) < 32 or "." in value:
                    continue
                if (start > 0 and text[start - 1] == "@") or (
                    end < len(text) and text[end] == "@"
                ):
                    continue
                if start > 0 and text[start - 1] == "~":
                    continue
                token_start, token_end = _surrounding_token_span(text, start, end)
                if "://" in text[token_start:token_end]:
                    prefix = text[token_start:start]
                    if not (prefix.endswith("=") and ("?" in prefix or "#" in prefix)):
                        continue
                if ("/" in value or "+" in value) and not _is_high_entropy_base64(value):
                    continue
            matches.append((kind, start, end))
    return matches


def edge_token_spans(text: str) -> list[tuple[int, int]]:
    """Return (start, end) spans of token-shaped runs for lines touching a frame edge."""
    spans: list[tuple[int, int]] = []
    for match in _EDGE_TOKEN_RUN.finditer(text):
        value = match[0]
        if not (
            any(("A" <= ch <= "Z") or ("a" <= ch <= "z") for ch in value)
            and any("0" <= ch <= "9" for ch in value)
        ):
            continue
        if _is_path_like(value):
            continue
        if _shannon_entropy(value) < 3.0:
            continue
        spans.append(match.span())
    return spans


def text_sha256(text: str) -> str:
    """Return the hex SHA-256 of text after casefolding and removing all whitespace."""
    normalized = "".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()

"""Deterministic checks comparing a finished render against its video brief."""

from __future__ import annotations

import dataclasses
import difflib
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from yap_studio.brief import load_brief
from yap_studio.checks.model import BRIEF_CHECK_IDS, Finding, format_time
from yap_studio.checks.platform import check_platform, load_presets
from yap_studio.errors import YapError
from yap_studio.ffmpeg import MediaInfo
from yap_studio.project.model import Brief, CutWord, load_cut_words, parse_document

SCHEMA = "yap-studio/brief-checks@1"
_TOKEN_RE = re.compile(r"[^\W_]+")
_PLATFORM_NORM_RE = re.compile(r"[^a-z0-9]+")
_VERSION_ID_RE = re.compile(r"v[1-9][0-9]*\Z")
_MUST_SAY_RATIO = 0.85
_KEYWORD_RATIO = 0.8
_HOOK_WINDOW_S = 5.0
_PLATFORM_ALIASES = {
    "ytshorts": "shorts",
    "youtubeshorts": "shorts",
    "instagram": "reels",
    "ig": "reels",
    "igreels": "reels",
    "instagramreels": "reels",
    "reel": "reels",
}
_STOPWORDS = frozenset({
    "a", "an", "the", "to", "of", "and", "or", "for", "in", "on", "at",
    "my", "your", "you", "i", "me", "it", "is", "this", "that", "with",
    "be", "do", "just", "so", "our", "we", "us", "can", "will", "if",
    "then", "them", "they", "about", "from", "up", "out",
})


def _skipped(reason: str) -> dict[str, Any]:
    return {"ran": False, "met": None, "reason": reason}


def _tokens(text: str) -> list[str]:
    cleaned = text.lower().replace("'", "").replace("\u2019", "")
    return _TOKEN_RE.findall(cleaned)


def _norm_platform(name: str) -> str:
    return _PLATFORM_NORM_RE.sub("", name.lower())


def _seconds_text(value: float) -> str:
    return f"{round(value, 2):g} s"


def _key_words(text: str) -> list[str]:
    tokens = _tokens(text)
    filtered = [tok for tok in tokens if len(tok) >= 2 and tok not in _STOPWORDS]
    chosen = filtered if filtered else tokens
    return list(dict.fromkeys(chosen))


def _keyword_present(key: str, token_set: set[str]) -> bool:
    if key in token_set:
        return True
    if len(key) < 4:
        return False
    key_len = len(key)
    for token in token_set:
        if len(token) < 4:
            continue
        token_len = len(token)
        if 2.0 * min(key_len, token_len) / (key_len + token_len) < _KEYWORD_RATIO:
            continue
        matcher = difflib.SequenceMatcher(None, key, token, autojunk=False)
        if (
            matcher.real_quick_ratio() >= _KEYWORD_RATIO
            and matcher.quick_ratio() >= _KEYWORD_RATIO
            and matcher.ratio() >= _KEYWORD_RATIO
        ):
            return True
    return False


def _match_keywords(
    keys: Sequence[str], window_tokens: Sequence[str]
) -> tuple[list[str], list[str]]:
    token_set = set(window_tokens)
    found: list[str] = []
    missing: list[str] = []
    for key in keys:
        if _keyword_present(key, token_set):
            found.append(key)
        else:
            missing.append(key)
    return found, missing


def _resolve_platforms(
    names: Sequence[str], presets: dict[str, dict[str, Any]]
) -> tuple[list[str], list[str]]:
    lookup: dict[str, str] = {}
    for pid, preset in presets.items():
        lookup[_norm_platform(pid)] = pid
        label = preset.get("label")
        if isinstance(label, str) and label.strip():
            lookup[_norm_platform(label)] = pid
    for alias, pid in _PLATFORM_ALIASES.items():
        if pid in presets:
            lookup[alias] = pid
    known: list[str] = []
    unknown: list[str] = []
    for raw in names:
        pid = lookup.get(_norm_platform(raw))
        if pid is not None:
            if pid not in known:
                known.append(pid)
        elif raw not in unknown:
            unknown.append(raw)
    return known, unknown


def _check_length(
    brief: Brief, duration_s: float | None
) -> tuple[list[Finding], dict[str, Any]]:
    if brief.length_s is None or not math.isfinite(brief.length_s) or brief.length_s <= 0:
        return [], _skipped("the brief has no length")
    if duration_s is None or not math.isfinite(duration_s) or duration_s < 0:
        return [], _skipped("no media facts")
    target = brief.length_s
    tolerance = max(0.10 * target, 5.0)
    diff = duration_s - target
    met = abs(diff) <= tolerance + 1e-9
    row = {
        "ran": True,
        "met": met,
        "reason": None,
        "duration_s": round(duration_s, 2),
        "target_s": target,
        "tolerance_s": round(tolerance, 2),
    }
    if met:
        return [], row
    direction = "over" if diff > 0 else "under"
    delta = _seconds_text(abs(diff))
    target_text = _seconds_text(target)
    action = (
        f"Trim about {delta} to get close to the {target_text} target, or update the brief length."
        if diff > 0
        else (
            f"Add about {delta} to get close to the {target_text} target, "
            "or update the brief length."
        )
    )
    finding = Finding(
        check="brief.length",
        severity="warn",
        message=(
            f"This video is {_seconds_text(duration_s)} long, {direction} the brief's "
            f"{target_text} target (within {_seconds_text(tolerance)})."
        ),
        suggested_action=action,
        evidence={
            "duration_s": round(duration_s, 2),
            "target_s": target,
            "tolerance_s": round(tolerance, 2),
        },
    )
    return [finding], row


def _check_platform(
    brief: Brief, info: MediaInfo | None, platform: str
) -> tuple[list[Finding], dict[str, Any]]:
    if not brief.platforms:
        return [], _skipped("the brief names no platform")
    presets = load_presets()
    known, unknown = _resolve_platforms(brief.platforms, presets)
    given = (platform or "none").strip().lower()
    if given == "none" and not known:
        return [], _skipped(f"no platform preset for {', '.join(unknown)}")
    if info is None:
        return [], _skipped("no media facts")

    if given == "none":
        plat_findings: list[Finding] = []
        for pid in known:
            plat_findings.extend(check_platform(info, presets[pid], name=pid))
        # Brief-selected presets are advice; an explicit --platform is the gate.
        plat_findings = [
            dataclasses.replace(finding, severity="warn")
            if finding.severity == "fail"
            else finding
            for finding in plat_findings
        ]
        met = not any(item.severity in {"warn", "fail"} for item in plat_findings)
        return plat_findings, {
            "ran": True,
            "met": met,
            "reason": None,
            "given": given,
            "platforms": known,
            "unknown": unknown,
        }

    if given in known and given in presets:
        plat_findings = check_platform(info, presets[given], name=given)
        met = not any(item.severity in {"warn", "fail"} for item in plat_findings)
        return [], {
            "ran": True,
            "met": met,
            "reason": None,
            "given": given,
            "platforms": known,
            "unknown": unknown,
        }

    checked_label = presets[given].get("label", given) if given in presets else given
    brief_names = ", ".join(brief.platforms)
    finding = Finding(
        check="brief.platform",
        severity="info",
        message=f"Checked for {checked_label}, but the brief names {brief_names}.",
        suggested_action=(
            f"Check against a platform in the brief ({brief_names}) or update the brief."
        ),
        evidence={
            "given": given,
            "brief_platforms": list(brief.platforms),
            "platforms": known,
            "unknown": unknown,
        },
    )
    return [finding], {
        "ran": True,
        "met": False,
        "reason": None,
        "given": given,
        "platforms": known,
        "unknown": unknown,
    }


def _line_found(line: str, kept_tokens: Sequence[str], raw_joined: str) -> bool:
    line_tokens = _tokens(line)
    if not line_tokens:
        return line.strip().lower() in raw_joined
    n = len(line_tokens)
    target = " ".join(line_tokens)
    target_len = len(target)
    total = len(kept_tokens)
    for size in (n, n - 1, n + 1):
        if size < 1 or size > total:
            continue
        for start in range(total - size + 1):
            window = " ".join(kept_tokens[start : start + size])
            if window == target:
                return True
            window_len = len(window)
            if 2.0 * min(target_len, window_len) / (target_len + window_len) < _MUST_SAY_RATIO:
                continue
            matcher = difflib.SequenceMatcher(None, target, window, autojunk=False)
            if (
                matcher.real_quick_ratio() >= _MUST_SAY_RATIO
                and matcher.quick_ratio() >= _MUST_SAY_RATIO
                and matcher.ratio() >= _MUST_SAY_RATIO
            ):
                return True
    return False


def _check_must_say(
    brief: Brief, words: Sequence[CutWord] | None
) -> tuple[list[Finding], dict[str, Any]]:
    if not brief.must_say:
        return [], _skipped("the brief has no must-say lines")
    if words is None:
        return [], _skipped("no transcript")
    kept_tokens = [tok for word in words for tok in _tokens(word.text)]
    raw_joined = " ".join(word.text for word in words).lower()
    missing: list[str] = []
    findings: list[Finding] = []
    for line in brief.must_say:
        if not _line_found(line, kept_tokens, raw_joined):
            missing.append(line)
            findings.append(
                Finding(
                    check="brief.must_say",
                    severity="warn",
                    message=f"Must-say line from the brief is missing: '{line}'.",
                    suggested_action=(
                        "Restore the segment with this line, re-record it, or update the brief."
                    ),
                    evidence={"line": line},
                )
            )
    return findings, {
        "ran": True,
        "met": not missing,
        "reason": None,
        "missing": missing,
    }


def _asked(tokens: list[str], request: list[str], prior: list[str]) -> bool:
    """Require the action and its object together, allowing optional timing cues."""
    action, *objects = request
    for index, token in enumerate(tokens):
        if token != action:
            continue
        before = tokens[max(0, index - 4):index]
        if any(t in {"no", "not", "never", "dont", "cannot", "cant", "wont",
                     "shouldnt", "didnt", "without"} for t in (prior + before)[-4:]):
            continue
        if (before and before[-1] != "please"
                and " ".join(before[-2:]) not in {"can you", "could you", "will you", "would you"}
                and before[-3:] != ["go", "ahead", "and"]
                and not (index == 1 and before[-1] in {"now", "so", "just"})):
            continue
        # Keep pronouns and prepositions: "send it for feedback" is not "send feedback".
        following = (word for word in tokens[index + 1:] if word not in {"a", "an", "the"})
        if action == "comment" and tokens[index + 1:index + 3] == ["the", "word"] and (
            objects and objects[0] != "word"
        ):
            next(following)
        if all(next(following, None) in {key, key + "s"} for key in objects):
            return True
    return False


def _check_ask(
    brief: Brief, words: Sequence[CutWord] | None, duration_s: float | None
) -> tuple[list[Finding], dict[str, Any]]:
    if not brief.ask or brief.ask.casefold().strip() in {"no ask", "none"}:
        return [], _skipped("the brief has no ask")
    if words is None:
        return [], _skipped("no transcript")
    if duration_s is None or not math.isfinite(duration_s) or duration_s < 0:
        return [], _skipped("no media facts")
    keys = _key_words(brief.ask)
    if not keys:
        return [], _skipped("the brief has no ask")
    window_start = max(0.0, min(duration_s * 0.75, duration_s - 15.0))
    closing = " ".join(
        ("\n" if i and word.start - words[i - 1].end >= 0.6 else "") + word.text
        for i, word in enumerate(words) if word.end > window_start
    ).strip()
    lines = re.split(r"(?<=[.!?])\s+", closing)
    found, missing = _match_keywords(keys, _tokens(closing))
    request = [word for word in _tokens(brief.ask) if word not in {"a", "an", "the"}] or keys
    while len(request) > 1 and request[0] in {"please", "now"}:
        request.pop(0)
    while len(request) > 1 and request[-1] in {"now", "today", "below", "it"}:
        request.pop()
    met = False
    for line in lines:
        prior: list[str] = []
        for clause in re.split(r"[,;:—\n]", line):
            tokens = _tokens(clause)
            if _asked(tokens, request, prior):
                met = True
                break
            if tokens:
                prior = tokens[-1:]
        if met:
            break
    window_start_rounded = round(window_start, 2)
    row = {
        "ran": True,
        "met": met,
        "reason": None,
        "window_start_s": window_start_rounded,
        "found": found,
        "missing": missing,
    }
    if met:
        return [], row
    closest = max(lines, key=lambda line: len(set(_tokens(line)).intersection(keys)))
    excerpt = f' Check the closing line “{closest[:200]}”' if closest else ""
    finding = Finding(
        check="brief.ask",
        severity="warn",
        message=(
            f"Could not confirm the request '{brief.ask}' after {format_time(window_start)}."
            f"{excerpt}"
        ),
        time_s=window_start_rounded,
        suggested_action="Check whether the speaker asked viewers to do this in their own words.",
        evidence={
            "ask": brief.ask,
            "window_start_s": window_start_rounded,
            "found": found,
            "missing": missing,
        },
    )
    return [finding], row


def _check_hook(
    brief: Brief, words: Sequence[CutWord] | None, hook_text: str | None
) -> tuple[list[Finding], dict[str, Any]]:
    if not brief.hook:
        return [], _skipped("the brief has no hook")
    if words is None:
        return [], _skipped("no transcript")
    keys = _key_words(brief.hook)
    if not keys:
        return [], _skipped("the brief has no hook")
    opening_tokens = [
        tok for word in words if word.start < _HOOK_WINDOW_S for tok in _tokens(word.text)
    ]
    has_text_hook = bool(hook_text and hook_text.strip())
    if has_text_hook and hook_text is not None:
        opening_tokens.extend(_tokens(hook_text))
    found, missing = _match_keywords(keys, opening_tokens)
    met = len(found) * 2 >= len(keys)
    row = {
        "ran": True,
        "met": met,
        "reason": None,
        "found": found,
        "missing": missing,
        "text_hook": has_text_hook,
    }
    if met:
        return [], row
    finding = Finding(
        check="brief.hook",
        severity="info",
        message=f"The opening 5 seconds did not closely match the brief's hook ('{brief.hook}').",
        time_s=0.0,
        suggested_action=(
            "Check that the opening line or chosen text hook still delivers the hook you planned."
        ),
        evidence={
            "hook": brief.hook,
            "found": found,
            "missing": missing,
            "text_hook": has_text_hook,
        },
    )
    return [finding], row


def skipped_section(
    reason: str, *, brief: Brief | None = None, source: str | None = None
) -> dict[str, Any]:
    """Build a skipped brief-checks section with every check marked skipped."""
    return {
        "schema": SCHEMA,
        "ran": False,
        "reason": reason,
        "source": source,
        "revision": brief.revision if brief is not None else None,
        "approved": brief.approved if brief is not None else None,
        "met": 0,
        "total": 0,
        "missing": [],
        "checks": {check_id: _skipped(reason) for check_id in BRIEF_CHECK_IDS},
    }


def check_brief(
    brief: Brief,
    words: Sequence[CutWord] | None,
    *,
    duration_s: float | None,
    info: MediaInfo | None,
    platform: str = "none",
    hook_text: str | None = None,
    source: str | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Run deterministic brief checks against render facts and kept words."""
    effective_duration = (
        duration_s if duration_s is not None else (info.duration_s if info is not None else None)
    )
    findings: list[Finding] = []
    checks: dict[str, dict[str, Any]] = {}
    for check_id, result in (
        ("brief.length", _check_length(brief, effective_duration)),
        ("brief.platform", _check_platform(brief, info, platform)),
        ("brief.must_say", _check_must_say(brief, words)),
        ("brief.ask", _check_ask(brief, words, effective_duration)),
        ("brief.hook", _check_hook(brief, words, hook_text)),
    ):
        check_findings, row = result
        findings.extend(check_findings)
        checks[check_id] = row

    missing_labels: list[str] = []
    if checks["brief.length"]["ran"] and not checks["brief.length"]["met"]:
        missing_labels.append("length")
    if checks["brief.platform"]["ran"] and not checks["brief.platform"]["met"]:
        missing_labels.append("platform")
    if checks["brief.must_say"]["ran"] and not checks["brief.must_say"]["met"]:
        for line in checks["brief.must_say"]["missing"]:
            missing_labels.append(f"must-say '{line}'")
    if checks["brief.ask"]["ran"] and not checks["brief.ask"]["met"]:
        missing_labels.append("ask")
    if checks["brief.hook"]["ran"] and not checks["brief.hook"]["met"]:
        missing_labels.append("hook")

    ran_rows = [row for row in checks.values() if row["ran"]]
    total = len(ran_rows)
    met = sum(1 for row in ran_rows if row["met"])
    section_ran = total > 0
    section = {
        "schema": SCHEMA,
        "ran": section_ran,
        "reason": None if section_ran else "no brief checks could run",
        "source": source,
        "revision": brief.revision,
        "approved": brief.approved,
        "met": met,
        "total": total,
        "missing": missing_labels,
        "checks": checks,
    }
    return findings, section


def _project_root_for(media: Path) -> Path | None:
    resolved = Path(media).resolve()
    for candidate in (resolved.parent, resolved.parent.parent, resolved.parent.parent.parent):
        if (candidate / "project.json").is_file():
            return candidate
    return None


def load_hook_text(root: Path) -> str | None:
    """Return the chosen text hook from plans/text-hook.json, or None when unavailable."""
    path = root / "plans" / "text-hook.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_bytes())
        parsed = parse_document("text-hook", data, filename="plans/text-hook.json")
    except (YapError, OSError, UnicodeError, ValueError, TypeError):
        return None
    chosen = getattr(parsed, "chosen", None)
    return chosen if isinstance(chosen, str) and chosen.strip() else None


def brief_inputs(
    media: Path,
    project_dir: str | Path | None = None,
) -> tuple[Brief | None, tuple[CutWord, ...] | None, str | None, str | None, str | None]:
    """Locate the brief, kept words, and chosen text hook for a render path."""
    resolved = Path(media).resolve()
    if project_dir is not None:
        candidate = Path(project_dir).resolve()
        root = candidate if (candidate / "project.json").is_file() else None
    else:
        root = _project_root_for(resolved)
    if root is None:
        return None, None, None, None, "no project next to this render"

    rel = resolved.relative_to(root) if resolved.is_relative_to(root) else None
    if (
        rel is not None
        and len(rel.parts) == 3
        and rel.parts[0] == "versions"
        and _VERSION_ID_RE.fullmatch(rel.parts[1]) is not None
    ):
        from yap_studio.feedback.versions import load_version, version_brief, version_cut_words

        version_id = rel.parts[1]
        source = f"versions/{version_id}/brief.json"
        try:
            manifest = load_version(root, version_id)
            brief = version_brief(manifest)
        except (YapError, OSError, ValueError) as exc:
            return None, None, None, source, f"cannot read the brief: {exc}"
        if brief is None:
            return None, None, None, None, "no brief"
        try:
            words: tuple[CutWord, ...] | None = version_cut_words(manifest).words
        except (YapError, OSError, ValueError):
            words = None
        return brief, words, load_hook_text(root), source, None

    source = "plans/brief.json"
    try:
        brief = load_brief(root)
    except (YapError, OSError, ValueError) as exc:
        return None, None, None, source, f"cannot read the brief: {exc}"
    if brief is None:
        return None, None, None, None, "no brief"
    words = None
    cut_words_path = root / "cut" / "cut-words.json"
    if cut_words_path.is_file():
        try:
            words = load_cut_words(cut_words_path).words
        except (YapError, OSError, ValueError):
            words = None
    return brief, words, load_hook_text(root), source, None


def brief_report(
    media: Path,
    info: MediaInfo | None,
    *,
    platform: str,
    project_dir: str | Path | None = None,
) -> tuple[list[Finding], dict[str, Any]]:
    """Run deterministic brief checks for a render, or return a skipped section."""
    brief, words, hook_text, source, reason = brief_inputs(media, project_dir=project_dir)
    if brief is None:
        return [], skipped_section(reason or "no brief", source=source)
    return check_brief(
        brief,
        words,
        duration_s=info.duration_s if info is not None else None,
        info=info,
        platform=platform,
        hook_text=hook_text,
        source=source,
    )


def brief_line(section: dict[str, Any]) -> str | None:
    """Summarize brief check outcomes for both reports and review pages."""
    if not section or not section.get("ran"):
        return None
    total = section.get("total", 0)
    if total <= 0:
        return None
    met = section.get("met", 0)
    missing = section.get("missing") or []
    if met == total and not missing:
        return f"all {total} met"
    if missing:
        return f"{met} of {total} met. Missing: {', '.join(missing)}"
    return f"{met} of {total} met"

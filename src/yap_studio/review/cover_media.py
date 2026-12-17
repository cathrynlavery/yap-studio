"""Recognize cover inputs before launching a video list."""

import json
import re
from pathlib import Path

OPTION_KEYS = ("png", "clip", "square", "svg", "path", "file")


def cover_reason(path: Path) -> str | None:
    """Return why a resolved media path belongs in a cover review."""
    path = path.resolve()
    if any(part.lower() in {"covers", "cover-gallery"} for part in path.parts[:-1]):
        return "cover directory"
    if re.search(r"(?<![a-z])covers?(?![a-z])", path.name, re.IGNORECASE):
        return "cover filename"
    for directory in list(path.parents)[:4]:
        try:
            package = json.loads((directory / "package.json").read_text(encoding="utf-8"))
            cover = package.get("cover") if isinstance(package, dict) else None
            options = cover.get("options") if isinstance(cover, dict) else None
            if not isinstance(options, list):
                continue
            for option in options:
                values = ([option] if isinstance(option, str) else
                          [option.get(key) for key in OPTION_KEYS]
                          if isinstance(option, dict) else [])
                for value in values:
                    if (isinstance(value, str) and value
                            and (directory / value).resolve() == path):
                        return "package cover option"
        except (OSError, ValueError, RuntimeError):
            continue
    return None

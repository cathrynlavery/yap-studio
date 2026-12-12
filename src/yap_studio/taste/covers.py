"""Cover decision proposals and pixel checks for approved cover preferences."""

from __future__ import annotations

import colorsys
import re
from itertools import combinations
from pathlib import Path

import numpy as np

from yap_studio import ffmpeg
from yap_studio.errors import InputError, YapError
from yap_studio.taste import store
from yap_studio.taste.model import PROPOSALS_SCHEMA, TasteError

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
CORAL_SHARE_LIMIT = 0.003
REPEAT_DISTANCE = 12


def is_cover(path: str | Path) -> bool:
    """Treat any independently reviewed still image as a cover."""
    return Path(path).suffix.lower() in IMAGE_SUFFIXES


def cover_rules(taste=None, proposals=None) -> dict:
    """Return approved cover preferences and pending cover proposals."""
    taste = store.load_taste() if taste is None else taste
    proposals = store.load_proposals() if proposals is None else proposals
    return {
        "rules": [r for r in taste.rules if r["scope"] == "covers" and r["status"] == "approved"],
        "proposals": [p for p in proposals.proposals
                      if p["scope"] == "covers" and p["status"] == "proposed"],
    }


def decision_proposals(
    *, media_path, media_sha256, decision, comments, video=None, cover_choice=None,
) -> list[dict]:
    """Build taste bodies from cover decisions, retaining the creator's words."""
    if decision not in ("approved", "scrapped", "notes"):
        raise TasteError("decision", "choose one of approved, scrapped, notes")
    path = Path(media_path)
    name = " ".join(path.name.split())
    name = name[:199] + "…" if len(name) > 200 else name
    body = {"scope": "covers", "condition": None, "machine": None}
    video_source = {}
    video_suffix = ""
    if video is not None:
        video_name = video.get("name")
        video_source = {
            "video_name": video_name,
            "video_sha256": video.get("sha256"),
            "video_version": video.get("version"),
        }
        if video_name:
            video_suffix = f" for {video_name}"
    if decision == "approved" and cover_choice is not None:
        source = {"type": "decision", "media_sha256": media_sha256, "media_name": path.name,
                  "decision": decision, **video_source}
        label, look_id = cover_choice["look_label"], cover_choice["look"]
        lines = cover_choice["lines"]
        words = " / ".join(lines)
        sentences = (
            f"Approved cover look: {label} ({look_id}) on {name}. "
            "Use this visual style as a reference.",
            f'Approved cover words: "{words}" on {name}. Use this wording as a reference.',
        )
        return [{**body, "sentence": sentence[:280].rstrip(), "sources": [{
            **source, "cover_part": part,
            **({"look_id": look_id} if part == "look" else {"lines": list(lines)}),
        }], "context": (f"Approved in review. File: {path}" + video_suffix)[:500]}
            for part, sentence in zip(("look", "words"), sentences, strict=True)]
    if decision != "notes":
        sentence = (f"Approved cover: {name} ({media_sha256[:12]}). "
                    "Use it as a reference for new covers."
                    if decision == "approved" else
                    f"Scrapped cover: {name} ({media_sha256[:12]}). Avoid covers like this one.")
        context = (f"Approved in review. File: {path}" if decision == "approved"
                   else f"Scrapped in review. File: {path}")
        return [{**body, "sentence": sentence, "sources": [{
            "type": "decision", "media_sha256": media_sha256, "media_name": path.name,
            "decision": decision, **video_source,
        }], "context": (context + video_suffix)[:500]}]
    bodies = []
    for comment in comments:
        text = " ".join(comment.text.split())
        if comment.done is not None or not text:
            continue
        bodies.append({**body, "sentence": "Cover note: " + text[:268].rstrip(), "sources": [{
            "type": "comment", "media_sha256": media_sha256, "comment_id": comment.id,
            "label": comment.kind if comment.kind in ("keep", "fix") else None,
            "start_frame": None, "end_frame": None, "quote": comment.text[:500],
        }], "context": (f"Note on cover {path.name}. File: {path}" + video_suffix)[:500]})
    return bodies


def record_cover_decision(
    *, media_path, media_sha256, decision, comments=(), video=None, cover_choice=None,
) -> list[dict]:
    """Queue cover taste proposals without approving any rule."""
    if not is_cover(media_path):
        return []
    bodies = decision_proposals(media_path=media_path, media_sha256=media_sha256,
                                decision=decision, comments=comments, video=video,
                                cover_choice=cover_choice)
    if not bodies:
        return []
    return [{"id": item.id, "status": item.status} for item in store.add_proposals({
        "schema": PROPOSALS_SCHEMA, "proposals": bodies,
    })]


def is_coral_hex(color: str) -> bool:
    """Recognize saturated, bright reds and oranges in a six-digit hex colour."""
    if not isinstance(color, str) or re.fullmatch(r"#[0-9a-fA-F]{6}", color) is None:
        return False
    hue, saturation, value = colorsys.rgb_to_hsv(
        *(int(color[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    return (hue * 360 <= 40 or hue * 360 >= 345) and saturation >= .55 and value >= .55


def coral_share(rgb: np.ndarray, alpha: np.ndarray | None = None
                ) -> tuple[float, tuple[int, int, int] | None]:
    """Measure visible coral pixels as a share of all pixels, with their median colour."""
    pixels = rgb.astype(np.float64)
    maximum = pixels.max(axis=-1)
    chroma = maximum - pixels.min(axis=-1)
    red, green, blue = np.moveaxis(pixels, -1, 0)
    # Only the red hue sector can fall within the coral range of 5 to 30 degrees.
    hue = np.divide(60 * (green - blue), chroma, out=np.zeros_like(chroma), where=chroma > 0)
    saturation = np.divide(chroma, maximum, out=np.zeros_like(chroma), where=maximum > 0)
    coral = ((red == maximum) & (hue >= 5) & (hue <= 30)
             & (saturation >= .70) & (maximum >= .80 * 255))
    if alpha is not None:
        coral &= alpha >= 128
    if not coral.any():
        return 0.0, None
    return float(coral.mean()), tuple(int(c) for c in np.median(rgb[coral], axis=0))


def shot_hash(rgb: np.ndarray, alpha: np.ndarray | None = None) -> int:
    """Return a 64-bit difference hash, compositing transparency over white."""
    if alpha is not None:
        opacity = alpha[..., None] / 255
        rgb = rgb * opacity + 255 * (1 - opacity)
    gray = rgb @ np.array([.299, .587, .114])
    height, width = gray.shape
    rows = np.linspace(0, height, 9, dtype=int)
    columns = np.linspace(0, width, 10, dtype=int)
    small = np.array([
        [gray[y:max(y + 1, end_y), x:max(x + 1, end_x)].mean()
         for x, end_x in zip(columns[:-1], columns[1:], strict=True)]
        for y, end_y in zip(rows[:-1], rows[1:], strict=True)
    ])
    value = 0
    for bit in (small[:, 1:] > small[:, :-1]).flat:
        value = (value << 1) | int(bit)
    return value


def _rgb(path: Path) -> np.ndarray:
    if not is_cover(path) or not path.is_file():
        raise InputError(str(path), "expected a readable cover image")
    try:
        raw = ffmpeg.run([
            "ffmpeg", "-v", "error", "-i", str(path), "-vf", "scale=360:640",
            "-frames:v", "1", "-pix_fmt", "rgba", "-f", "rawvideo", "pipe:1",
        ], timeout_s=90, binary=True).stdout
    except (YapError, OSError) as exc:
        raise InputError(str(path), "cannot decode cover image") from exc
    if len(raw) != 360 * 640 * 4:
        raise InputError(str(path), "cannot decode cover image")
    return np.frombuffer(raw, dtype=np.uint8).reshape(640, 360, 4)


def check_covers(paths, *, rules=None) -> dict:
    """Check cover pixels and repeated shots only against approved machine rules."""
    if rules is None:
        rules = cover_rules()["rules"]
    machine_rules = [r for r in rules if r["scope"] == "covers" and r["status"] == "approved"
                     and r["machine"] is not None and r["machine"]["kind"] == "cover_check"]
    enforced = [r for r in machine_rules if r["condition"] is None]
    skipped = [{"rule_id": r["id"], "reason": "condition_needs_judgement"}
               for r in machine_rules if r["condition"] is not None]
    images = [(str(p), _rgb(Path(p).expanduser())) for p in paths]
    findings = []
    for rule in enforced:
        check = rule["machine"]["rule"]
        if check == "no_coral_text":
            for path, rgba in images:
                share, color = coral_share(rgba[..., :3], rgba[..., 3])
                if share >= CORAL_SHARE_LIMIT:
                    findings.append({
                        "rule_id": rule["id"], "check": check, "status": "fail", "paths": [path],
                        "message": f"Coral text or a flat coral fill in {Path(path).name}.",
                        "evidence": {"share": round(share, 4),
                                     "color": "#" + "".join(f"{c:02X}" for c in color)},
                    })
        elif check == "no_repeated_shot":
            hashes = [(path, shot_hash(rgba[..., :3], rgba[..., 3])) for path, rgba in images]
            for (first, a), (second, b) in combinations(hashes, 2):
                distance = (a ^ b).bit_count()
                if distance <= REPEAT_DISTANCE:
                    findings.append({
                        "rule_id": rule["id"], "check": check, "status": "fail",
                        "paths": [first, second],
                        "message": f"Repeated shot: {Path(first).name} and {Path(second).name}.",
                        "evidence": {"distance": distance},
                    })
    return {"checked": [path for path, _ in images], "rules": [r["id"] for r in enforced],
            "findings": findings, "skipped": skipped,
            "status": "fail" if findings else "pass" if enforced else "no_rules"}

"""Cover mockup discovery and review-list group labels."""

from pathlib import Path


def cover_mockups(cover: Path) -> list[tuple[str, str, Path]]:
    """Find at most one local, regular image for each feed view, in display order."""
    parent = cover.parent.resolve()
    directories = (parent / "feed-mockups", parent)
    allowed = set(directories)
    found = []
    for suffix, label in (("feed-1", "Feed 1"), ("feed-2", "Feed 2"),
                          ("feed-3", "Feed 3"), ("grid", "Profile grid")):
        for directory in directories:
            for extension in (".png", ".jpg", ".jpeg"):
                candidate = directory / f"{cover.stem}-{suffix}{extension}"
                try:
                    resolved = candidate.resolve()
                    if resolved.parent in allowed and resolved.is_file():
                        found.append((suffix, label, candidate))
                        break
                except (OSError, RuntimeError):
                    continue
            else:
                continue
            break
    return found


def cover_group_name(parent: Path) -> str:
    """Name a covers or feed-mockups directory after its video folder."""
    if parent.name == "feed-mockups":
        parent = parent.parent
    if parent.name == "covers":
        parent = parent.parent
    return parent.name

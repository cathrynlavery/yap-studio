"""Cover recognition at the video-list input boundary."""

import json
from pathlib import Path

import pytest

from yap_studio.review.cover_media import cover_reason


@pytest.mark.parametrize("name", [
    "covers/plain.mp4", "COVERS/plain.mp4", "cover-gallery/plain.mov",
    "Cover-Gallery/plain.png", "c-cover-01.png", "01--1-COVER-03.png", "covers.mp4",
    "cover.png", "cover2.mov", "2covers.mp4",
])
def test_cover_paths(tmp_path: Path, name: str) -> None:
    assert cover_reason(tmp_path / name) is not None


@pytest.mark.parametrize("name", [
    "discover-tips.mp4", "recovered.mp4", "covering.mp4", "mycovers.mp4",
    "covers-extra/plain.mp4", "video.mp4",
])
def test_video_paths(tmp_path: Path, name: str) -> None:
    assert cover_reason(tmp_path / name) is None


@pytest.mark.parametrize("depth", range(5))
@pytest.mark.parametrize("key", [None, "png", "clip", "square", "svg", "path", "file"])
def test_package_options(tmp_path: Path, depth: int, key: str | None) -> None:
    media = tmp_path.joinpath(*(["nested"] * depth), "option.mp4")
    value = str(media.relative_to(tmp_path))
    option = value if key is None else {key: value, "other": "ignored.png"}
    (tmp_path / "package.json").write_text(json.dumps({"cover": {"options": [option]}}))
    assert (cover_reason(media) is not None) == (depth <= 3)


@pytest.mark.parametrize("document", [
    "{", "[]", '{"cover": []}', '{"cover": {"options": "option.mp4"}}',
    '{"cover": {"options": [null, 3, {}, {"png": null}, {"path": "other.mp4"}]}}',
])
def test_invalid_packages_are_ignored(tmp_path: Path, document: str) -> None:
    (tmp_path / "package.json").write_text(document)
    assert cover_reason(tmp_path / "option.mp4") is None


def test_unreadable_package_and_resolved_paths(tmp_path: Path) -> None:
    (tmp_path / "package.json").mkdir()
    assert cover_reason(tmp_path / "option.mp4") is None
    directory = tmp_path / "covers"
    directory.mkdir()
    media = directory / "option.mp4"
    media.touch()
    alias = tmp_path / "alias.mp4"
    alias.symlink_to(media)
    assert cover_reason(alias) is not None


def test_absolute_and_normalized_package_paths(tmp_path: Path) -> None:
    media = tmp_path / "option.mp4"
    (tmp_path / "package.json").write_text(json.dumps({
        "cover": {"options": [{"path": str(tmp_path / "nested" / ".." / media.name)}]},
    }))
    assert cover_reason(media) is not None

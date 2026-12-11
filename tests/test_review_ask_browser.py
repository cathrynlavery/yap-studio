"""Real phone and desktop ask flows against a loopback review server."""

from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
import threading
from pathlib import Path

import pytest

from yap_studio.feedback.versions import save_version
from yap_studio.project.model import CutWords
from yap_studio.project.receipts import projection_sha256
from yap_studio.receipt import sha256_file
from yap_studio.review.launch import version_video
from yap_studio.review.media import probe_media
from yap_studio.review.server import ReviewServer
from yap_studio.review.store import ReviewStore

pytestmark = pytest.mark.skipif(
    not os.environ.get("CI") and (
        not os.environ.get("YAP_STUDIO_PUPPETEER") or not os.environ.get("YAP_STUDIO_CHROME")),
    reason="set YAP_STUDIO_PUPPETEER and YAP_STUDIO_CHROME for the real browser flow",
)
ROOT = Path(__file__).resolve().parents[1]


def _make_clip(path: Path, color: str, size: str, duration: int) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         f"color=c={color}:s={size}:r=30:d={duration}", "-c:v", "libx264",
         "-preset", "ultrafast", "-pix_fmt", "yuv420p", str(path)],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
    )


def _make_cover(path: Path, color: str, size: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
         f"color=c={color}:s={size}", "-frames:v", "1", str(path)],
        stdin=subprocess.DEVNULL, capture_output=True, timeout=60, check=True,
    )


def _seed_store(store_dir: Path, media: Path, before: Path, after: Path) -> tuple[ReviewStore, str]:
    store = ReviewStore(store_dir)
    info = probe_media(media)
    digest = sha256_file(media)
    facts = info.facts(digest)
    store.add_comment(
        digest, facts, {"kind": "fix", "start_frame": 15, "text": "Trim the pause at the start."}
    )
    store.add_ask(
        digest,
        facts,
        {"kind": "fix", "start_frame": 45, "text": "Should we keep this opening take or switch?"},
        options=["Keep", "Use the other take"],
        before=before,
        after=after,
    )
    return store, digest


def _seed_conflict_project(
    project_dir: Path, store_dir: Path, media: Path, before: Path, after: Path,
) -> tuple[ReviewStore, ReviewServer, str]:
    project_dir.mkdir(parents=True, exist_ok=True)
    for rel, data in (
        ("project.json", {"schema": "yap-studio/project@1", "name": "sample-video",
                          "takes": [{"id": "t1", "path": "takes/t1.mp4"}]}),
        ("edit.json", {"schema": "yap-studio/edit@1", "words_sha256": {}, "segments": []}),
        ("timeline/agent.json", {"schema": "yap-studio/timeline@1", "elements": []}),
        ("cut/cut-words.json", CutWords("output", {}, ()).to_dict()),
        ("cut/spans.json", {"fps": "30/1", "segments": []}),
    ):
        target = project_dir / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(data) + "\n", encoding="utf-8")
    shutil.copyfile(media, project_dir / "cut" / "cut.mp4")
    (project_dir / "cut" / "receipt.json").write_text(
        json.dumps({
            "schema": "yap-studio/stage-receipt@1",
            "status": "verified",
            "inputs": {
                "edit.json": sha256_file(project_dir / "edit.json"),
                "removals:applied": projection_sha256([]),
                "take:t1": "b" * 64,
                "words:t1": "a" * 64,
            },
            "outputs": [
                {"path": name, "sha256": sha256_file(project_dir / name)}
                for name in ("cut/cut.mp4", "cut/spans.json", "cut/cut-words.json")
            ],
            "plan": {
                "fps": "30/1",
                "total_frames": 90,
                "pieces": [{"segment_id": "s1", "take": "t1", "out_f0": 0, "n_frames": 90,
                            "src_t0": "0", "src_t1": "3"}],
            },
        }) + "\n",
        encoding="utf-8",
    )
    save_version(project_dir)
    store = ReviewStore(store_dir)
    video = version_video([str(project_dir)], store, lambda _: [])
    digest = video.sha256
    facts = video.media.facts(digest)
    store.add_comment(
        digest, facts, {"kind": "fix", "start_frame": 15, "text": "Trim the pause at the start."}
    )
    store.add_ask(
        digest,
        facts,
        {"kind": "fix", "start_frame": 45, "text": "Should we keep this opening take or switch?"},
        options=["Keep", "Use the other take"],
        before=before,
        after=after,
    )
    store.add_ask(
        digest,
        facts,
        {"kind": "fix", "start_frame": 75, "text": "Keep the music under this line?"},
        options=["Keep", "Drop music"],
    )
    server = ReviewServer(video.media, digest, None, store, series=video.series)
    return store, server, digest


def test_review_ask_phone_and_desktop(tmp_path: Path) -> None:
    assert os.environ.get("YAP_STUDIO_PUPPETEER"), "Puppeteer is required in CI"
    assert os.environ.get("YAP_STUDIO_CHROME"), "Chrome is required in CI"

    media = tmp_path / "portrait.mp4"
    before = tmp_path / "before.mp4"
    after = tmp_path / "after.mp4"
    cover = tmp_path / "cover.png"
    _make_clip(media, "0x345678", "1080x1920", 3)
    _make_clip(before, "0x884422", "540x960", 1)
    _make_clip(after, "0x226644", "540x960", 1)
    _make_cover(cover, "0x2d4a6e", "1080x1920")

    info = probe_media(media)
    mobile_store, digest = _seed_store(tmp_path / "mobile-store", media, before, after)
    desktop_store, _ = _seed_store(tmp_path / "desktop-store", media, before, after)
    conflict_store, conflict_server, conflict_digest = _seed_conflict_project(
        tmp_path / "conflict-project", tmp_path / "conflict-store", media, before, after
    )

    cover_info = probe_media(cover)
    cover_digest = sha256_file(cover)
    cover_facts = cover_info.facts(cover_digest)
    cover_store = ReviewStore(tmp_path / "cover-store")
    cover_data = (
        {"text": "Does the headline sit clearly above the face?",
         "start_frame": 0, "pin": {"x": 0.5, "y": 0.3, "frame": 0}}
        if cover_facts.cfr
        else {"text": "Does the headline sit clearly above the face?",
              "start_s": 0.0, "pin": {"x": 0.5, "y": 0.3, "time_s": 0.0}}
    )
    cover_store.add_ask(
        cover_digest, cover_facts, cover_data, options=["Looks good", "Move higher"]
    )

    mobile_server = ReviewServer(info, digest, None, mobile_store)
    desktop_server = ReviewServer(info, digest, None, desktop_store)
    cover_server = ReviewServer(cover_info, cover_digest, None, cover_store)
    servers = (mobile_server, desktop_server, cover_server, conflict_server)
    threads = [
        threading.Thread(target=server.serve_forever, daemon=True)
        for server in servers
    ]
    for thread in threads:
        thread.start()

    result_file = tmp_path / "result.json"
    shots = Path(os.environ.get("YAP_STUDIO_ASK_SHOTS", str(tmp_path / "shots")))
    try:
        result = subprocess.run(
            ["node", str(ROOT / "tests/js/review-ask-browser.mjs"),
             mobile_server.url, desktop_server.url, cover_server.url, conflict_server.url,
             str(result_file), str(shots)],
            stdin=subprocess.DEVNULL, capture_output=True, text=True,
            timeout=120, check=False,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        results = json.loads(result_file.read_text())
        assert [item["name"] for item in results] == [
            "mobile", "desktop", "mobile-cover", "two-device-conflict",
        ]
        assert results[0]["scrollBefore"] <= 390
        assert results[0]["scrollAfter"] <= 390
        assert results[2]["scrollWidth"] <= 390
        assert results[3]["phoneScrollWidth"] <= 390

        for store in (mobile_store, desktop_store):
            asks = [comment for comment in store.comments(digest) if comment.ask is not None]
            assert len(asks) == 1
            answer = asks[0].ask["answer"]
            assert answer is not None
            assert answer["choice"] == "Keep"
            assert answer["by"]
            assert asks[0].ask["rev"] == 1

        conflict_asks = {
            comment.id: comment for comment in conflict_store.comments(conflict_digest)
            if comment.ask is not None
        }
        assert conflict_asks["c2"].ask["answer"]["choice"] == "Use the other take"
        assert conflict_asks["c2"].ask["rev"] == 2
        assert conflict_asks["c3"].ask["answer"]["choice"] == "Drop music"
        assert conflict_asks["c3"].ask["rev"] == 2

        cover_asks = [
            comment for comment in cover_store.comments(cover_digest) if comment.ask is not None
        ]
        assert len(cover_asks) == 1
        cover_answer = cover_asks[0].ask["answer"]
        assert cover_answer is not None
        assert cover_answer["choice"] == "Looks good"
        assert cover_answer["by"]
        assert cover_asks[0].ask["rev"] == 1

        for name, expected_size in (
            ("mobile-ask.png", (390, 844)),
            ("mobile-answered.png", (390, 844)),
            ("desktop-ask.png", (1440, 900)),
            ("desktop-answered.png", (1440, 900)),
            ("mobile-cover-ask.png", (390, 844)),
            ("phone-conflict.png", (390, 844)),
            ("phone-send-blocked.png", (390, 844)),
        ):
            image = (shots / name).read_bytes()
            assert image[:8] == b"\x89PNG\r\n\x1a\n"
            assert struct.unpack(">II", image[16:24]) == expected_size
    finally:
        for server in servers:
            server.shutdown()
        for thread in threads:
            thread.join(timeout=10)
        for server in servers:
            server.server_close()

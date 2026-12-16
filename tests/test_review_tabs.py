"""Live covers grids, shared tabs and CLI launch flags."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import urlopen

import pytest
from test_review_detach import cleanup, command, records
from test_review_detach import review_env as review_env
from test_review_server import socket_access as socket_access

from yap_studio import ffmpeg, receipt
from yap_studio.cli import _review_media_paths, main
from yap_studio.review.media import probe_media
from yap_studio.review.server import ReviewServer, ReviewVideo
from yap_studio.review.store import ReviewStore
from yap_studio.review.tabs import SCHEMA, TabPublisher, read_tabs, tab_bar


@pytest.fixture
def media_files(tmp_path: Path) -> tuple[Path, Path]:
    clip, still = tmp_path / "sample-cover.mp4", tmp_path / "option.png"
    ffmpeg.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=64x96:r=30",
                "-t", "0.2", "-c:v", "libx264", str(clip)], timeout_s=30)
    ffmpeg.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=64x96",
                "-frames:v", "1", str(still)], timeout_s=30)
    return clip, still


@pytest.fixture
def live_review(media_files: tuple[Path, Path], tmp_path: Path, socket_access):
    videos = [ReviewVideo(probe_media(path), receipt.sha256_file(path)) for path in media_files]
    first, second = videos
    server = ReviewServer(first.media, first.sha256, None, ReviewStore(tmp_path / "data"),
                          token=first.token, additional_videos=[second], covers=True,
                          tabs=tmp_path / "tabs.json", tab="covers")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def _page(url: str) -> str:
    with urlopen(url, timeout=5) as response:
        assert response.status == 200
        return response.read().decode()


def test_covers_grid_plays_clip_and_keeps_item_pages(live_review: ReviewServer) -> None:
    page = _page(live_review.list_url)
    assert "Choose a cover" in page and "Choose a video" not in page
    assert '<ul class="cover-grid">' in page
    assert '<video class="cover-thumbnail"' in page
    assert 'muted autoplay loop playsinline preload="metadata"' in page
    assert f'src="v/1/media?t={live_review.videos[0].token}"' in page
    assert f'poster="v/1/api/thumbnail?t={live_review.videos[0].token}"' in page
    assert '<img class="cover-thumbnail"' in page
    assert f'src="v/2/api/thumbnail?t={live_review.videos[1].token}"' in page
    assert "Loading review" in _page(live_review.video_urls[0])
    with urlopen(live_review.video_urls[0].replace("/?", "/api/review?"), timeout=5) as response:
        assert json.load(response)["media"]["name"] == "sample-cover.mp4"


def test_video_list_shows_a_still_as_a_row(
    media_files: tuple[Path, Path], tmp_path: Path, socket_access,
) -> None:
    clip, still = media_files
    videos = [ReviewVideo(probe_media(path), receipt.sha256_file(path)) for path in (clip, still)]
    first, second = videos
    server = ReviewServer(first.media, first.sha256, None, ReviewStore(tmp_path / "data"),
                          token=first.token, additional_videos=[second], no_covers=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        page = _page(server.list_url)
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()
    assert '<ul class="cover-grid">' not in page
    assert "Choose a video" in page and "or cover" not in page
    assert "option.png" in page and "Still image" in page


class Links(HTMLParser):
    def __init__(self, page: str):
        super().__init__()
        self.links = []
        self.depth = 0
        self.feed(page)

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            assert self.depth == 0, "nested link"
            self.depth += 1
            self.links.append(dict(attrs))

    def handle_endtag(self, tag):
        if tag == "a":
            self.depth -= 1


def test_tabs_reread_and_secondary_links(live_review: ReviewServer) -> None:
    server = live_review
    assert 'class="review-tabs"' not in _page(server.list_url)
    document = {"schema": SCHEMA, "tabs": [
        {"id": "videos", "label": "Videos", "url": "https://example.org/videos", "waiting": 12},
        {"id": "covers", "label": "Covers", "url": "https://example.org/covers", "waiting": 9},
        {"id": "unsafe", "label": "<Bad>", "url": "javascript:alert(1)", "waiting": -1},
    ], "links": {str(server.media.path.resolve()): {
        "label": '3 covers <&"', "url": "https://example.org/gallery?a=1&b=2",
    }}}
    server.tabs.write_text(json.dumps(document))
    # Use video rows to exercise the secondary link outside the main row link.
    server.covers = False
    page = _page(server.list_url)
    assert page.index('<nav class="review-tabs"') < page.index('<header class="topbar"')
    assert "Videos (12)" in page and "Covers (9)" in page
    assert '<a class="review-tab" href="https://example.org/covers" aria-current="page">' in page
    assert '<a class="review-tab">&lt;Bad&gt;</a>' in page
    assert 'javascript:' not in page
    links = Links(page).links
    secondary = next(link for link in links if link.get("class") == "review-covers-link")
    assert secondary["href"] == "https://example.org/gallery?a=1&b=2"
    assert '3 covers &lt;&amp;&quot;' in page
    assert 'class="review-tabs"' not in _page(server.video_urls[0])
    document["tabs"][1]["waiting"] = 2
    server.tabs.write_text(json.dumps(document))
    assert "Covers (2)" in _page(server.list_url)
    server.tabs.write_text("{")
    assert 'class="review-tabs"' not in _page(server.list_url)


@pytest.mark.parametrize("tabs", [
    [{"id": "bad_id", "label": "Bad"}], [{"id": "ok", "label": ""}],
    [{"id": "ok", "label": "x" * 41}], [{"id": "x" * 33, "label": "Bad"}], [None],
])
def test_invalid_tab_entries_are_skipped(tabs: list) -> None:
    assert tab_bar({"tabs": tabs}, None) == ""


@pytest.mark.parametrize("count", [True, -1, 1.5, "3", None])
def test_invalid_waiting_counts_are_omitted(count: object) -> None:
    assert '>Videos</a>' in tab_bar({"tabs": [
        {"id": "videos", "label": "Videos", "url": "https://example.org", "waiting": count},
    ]}, "videos")


def test_tabs_schema_and_limit(tmp_path: Path) -> None:
    file = tmp_path / "tabs.json"
    for document in ([], {}, {"schema": SCHEMA, "tabs": [{}] * 7}):
        file.write_text(json.dumps(document))
        assert read_tabs(file) == {}
    file.unlink()
    file.mkdir()
    assert read_tabs(file) == {}


def test_publish_preserves_entries_and_updates_count(live_review: ReviewServer) -> None:
    server = live_review
    other = {"id": "videos", "label": "Videos", "url": "https://example.org", "waiting": 12}
    links = {"/media/clip.mp4": {"label": "3 covers", "url": "https://example.org/gallery"}}
    server.tabs.write_text(json.dumps({"schema": SCHEMA, "tabs": [other], "links": links}))
    server.publish_tab("https://example.org/covers?t=public")
    document = json.loads(server.tabs.read_text())
    entry = document["tabs"][1]
    assert entry["id"] == "covers" and entry["label"] == "Covers"
    assert entry["url"] == "https://example.org/covers?t=public" and entry["waiting"] == 2
    assert datetime.fromisoformat(entry["updated_at"]).utcoffset().total_seconds() == 0
    assert document["tabs"][0] == other and document["links"] == links
    before = server.tabs.read_bytes()
    server.tab_publisher.update()
    assert server.tabs.read_bytes() == before
    document["tabs"][1]["label"] = "Options"
    document["links"]["another"] = {"label": "Keep", "url": "https://example.org/keep"}
    server.tabs.write_text(json.dumps(document))
    server.store.approve_media(server.videos[0].sha256)
    server.store.scrap_media(server.videos[1].sha256)
    server.tab_publisher.update()
    updated = json.loads(server.tabs.read_text())
    assert updated["tabs"][1]["waiting"] == 0 and updated["tabs"][1]["label"] == "Options"
    assert updated["tabs"][0] == other and updated["links"] == document["links"]


def test_publisher_failure_warns_once(tmp_path: Path, caplog) -> None:
    file = tmp_path / "tabs.json"
    file.write_text("{")
    publisher = TabPublisher(file, "videos", "https://example.org", lambda: 1)
    publisher.update()
    publisher.update()
    assert len(caplog.records) == 1 and file.read_text() == "{"


def test_publishers_preserve_each_others_entries(tmp_path: Path) -> None:
    file = tmp_path / "tabs.json"
    links = {"/media/clip.mp4": {"label": "Gallery", "url": "https://example.org/gallery"}}
    file.write_text(json.dumps({"schema": SCHEMA, "tabs": [], "links": links}))
    publishers = [TabPublisher(file, tab, f"https://example.org/{tab}", lambda: 3)
                  for tab in ("videos", "covers")]
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda publisher: publisher.update(), publishers))
    document = json.loads(file.read_text())
    assert {tab["id"] for tab in document["tabs"]} == {"videos", "covers"}
    assert all(tab["waiting"] == 3 for tab in document["tabs"])
    assert document["links"] == links


def test_displaced_publisher_does_not_overwrite_replacement(tmp_path: Path, caplog) -> None:
    file = tmp_path / "tabs.json"
    first = TabPublisher(file, "videos", "https://example.org", lambda: 1)
    replacement = TabPublisher(file, "videos", "https://example.org", lambda: 1)
    first.start()
    replacement.start()
    try:
        assert first.owner != replacement.owner
        assert read_tabs(file)["tabs"][0]["owner"] == replacement.owner
        before = file.read_bytes()
        first.waiting = lambda: 9
        with caplog.at_level("INFO"):
            first.update()
            first.update()
        assert first.stopped.is_set()
        assert file.read_bytes() == before
        assert len(caplog.records) == 1
    finally:
        first.close()
        replacement.close()


@pytest.mark.parametrize("displaced", [False, True])
def test_server_close_clears_only_owned_tab(live_review: ReviewServer, displaced: bool) -> None:
    server = live_review
    other = {"id": "videos", "label": "Videos", "url": "https://example.org", "waiting": 12}
    entry = {"id": "covers", "label": "Options", "custom": "keep"}
    links = {"/media/clip.mp4": {"label": "Gallery", "url": "https://example.org/gallery"}}
    server.tabs.write_text(json.dumps({"schema": SCHEMA, "tabs": [other, entry], "links": links}))
    server.publish_tab(server.list_url)
    assert 'aria-current="page"' in _page(server.list_url)
    replacement = TabPublisher(server.tabs, "covers", "https://example.org/new", lambda: 7)
    if displaced:
        replacement.start()
    try:
        before = server.tabs.read_bytes()
        server.shutdown()
        server.server_close()
        server.tab_publisher.update()
        document = read_tabs(server.tabs)
        assert document["tabs"][0] == other and document["links"] == links
        assert document["tabs"][1].items() >= entry.items()
        assert server.tab_publisher.stopped.is_set()
        if displaced:
            assert server.tabs.read_bytes() == before
        else:
            assert document["tabs"][1]["url"] is None
            assert document["tabs"][1]["waiting"] is None
            assert '<a class="review-tab" aria-current="page">Options</a>' in tab_bar(
                document, "covers",
            )
    finally:
        replacement.close()


@pytest.mark.parametrize("suffix", ["feed-1", "feed-2", "feed-3", "grid"])
def test_cover_directory_skips_companion_mockups(tmp_path: Path, suffix: str) -> None:
    option, mockup, other = [tmp_path / name for name in
                             ("option.png", f"option-{suffix}.png", "other.png")]
    for file in (option, mockup, other):
        file.write_bytes(b"image")
    assert _review_media_paths([str(tmp_path)], covers=True) == [option, other]
    assert _review_media_paths([str(mockup)], covers=True) == [mockup]
    option.unlink()
    assert _review_media_paths([str(tmp_path)], covers=True) == [mockup, other]


@pytest.mark.parametrize("directory", [False, True])
def test_cli_refuses_cover_before_server_start(
    media_files: tuple[Path, Path], directory: bool, monkeypatch, capsys,
) -> None:
    clip = media_files[0]
    monkeypatch.setattr(ReviewServer, "__init__", lambda *_a, **_kw: pytest.fail("server started"))
    assert main(["review", str(clip.parent if directory else clip), "--no-open"]) == 2
    assert capsys.readouterr().err == (
        f"{clip.name} is a cover. Covers go in the cover gallery (cover_gallery.py build), "
        "not a video list; use --covers for a covers-only review.\n"
    )


@pytest.mark.parametrize("flags, message", [
    (["--covers", "--versions"], "cannot combine --covers with --versions"),
    (["--tab", "videos"], "--tab requires --tabs"),
    (["--publish-tab"], "--publish-tab requires --tab"),
    (["--tabs", "tabs.json", "--publish-tab"], "--publish-tab requires --tab"),
    (["--tabs", "tabs.json", "--tab", "INVALID"], "must match [a-z0-9-]{1,32}"),
])
def test_cli_flag_validation(flags: list[str], message: str, capsys) -> None:
    assert main(["review", "missing.mp4", *flags, "--json"]) == 2
    assert message in json.loads(capsys.readouterr().err)["error"]["message"]


@pytest.mark.parametrize("single", [True, False])
def test_cli_accepts_covers_and_publishes_public_list(
    media_files: tuple[Path, Path], tmp_path: Path, single: bool, monkeypatch, capsys,
    socket_access,
) -> None:
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    published = []

    def serve(server):
        published.append(read_tabs(server.tabs)["tabs"][0])

    monkeypatch.setattr(ReviewServer, "serve_forever", serve)
    tabs = tmp_path / "tabs.json"
    media = media_files[0] if single else media_files[0].parent
    assert main(["review", str(media), "--covers", "--tabs", str(tabs), "--tab", "covers",
                 "--publish-tab", "--public-base", "https://example.org", "--no-open",
                 "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    [entry] = published
    assert output["list"].startswith("https://example.org/?t=")
    assert entry["url"] == output["list"] and entry["waiting"] == (1 if single else 2)
    assert read_tabs(tabs)["tabs"][0]["url"] is None


@pytest.mark.e2e
def test_detached_flags_and_relaunch_record(
    media_files: tuple[Path, Path], tmp_path: Path, review_env: dict, socket_access,
) -> None:
    tabs = tmp_path / "tabs.json"
    try:
        result = command(review_env, str(media_files[0]), "--covers", "--tabs", str(tabs),
                         "--tab", "covers", "--publish-tab", "--detach", "--no-open", "--json")
        assert result.returncode == 0, result.stderr
        output = json.loads(result.stdout)
        assert '<video class="cover-thumbnail"' in _page(output["list"])
        assert 'aria-current="page"' in _page(output["list"])
        assert json.loads(tabs.read_text())["tabs"][0]["url"] == output["list"]
        [record] = records(review_env)
        saved = json.loads(record.read_text())
        for flag in ("--covers", "--tabs", "--tab", "--publish-tab"):
            assert flag in saved["command"]
        stopped = command(review_env, "--stop", "--json")
        assert stopped.returncode == 0, stopped.stderr
    finally:
        cleanup(review_env)

"""Review list page grouping for vertical shorts."""

from __future__ import annotations

import json
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path

from test_review_server import VIDEO, _in_process_request
from test_review_server import cover_server as cover_server

from yap_studio import receipt
from yap_studio.review import server as server_module
from yap_studio.review.server import ReviewServer, ReviewVideo


class _ListStructureParser(HTMLParser):
    """Capture list nesting, parent-child links, and section headings on the list page."""

    def __init__(self) -> None:
        super().__init__()
        self._stack: list[dict] = []
        self._in_h2 = False
        self._h2_text: list[str] = []
        self.top_links: list[str] = []
        self.nested_by_parent: dict[str, tuple[str, list[str]]] = {}
        self.sections: list[tuple[str, str, list[str]]] = []
        self.approved_links: list[str] = []
        self.scrapped_links: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        node = {"tag": tag, "attrs": attr_map, "link": None, "heading": "", "links": []}
        self._stack.append(node)
        if tag == "h2":
            self._in_h2 = True
            self._h2_text = []
        elif tag == "a" and "href" in attr_map and attr_map["href"]:
            href = attr_map["href"]
            for parent in reversed(self._stack[:-1]):
                if parent["tag"] == "li" and parent["link"] is None:
                    parent["link"] = href
                    break
            for parent in reversed(self._stack[:-1]):
                if parent["tag"] == "ul":
                    parent["links"].append(href)
                    break

    def handle_data(self, data: str) -> None:
        if self._in_h2:
            self._h2_text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "h2" and self._in_h2:
            self._in_h2 = False
            heading = "".join(self._h2_text)
            for parent in reversed(self._stack[:-1]):
                if parent["tag"] == "section":
                    parent["heading"] = heading
                    break
        while self._stack:
            node = self._stack.pop()
            if node["tag"] == tag:
                self._finish(node)
                return

    def _finish(self, node: dict) -> None:
        attrs = node["attrs"]
        tag = node["tag"]
        if tag == "ul":
            cls = attrs.get("class") or ""
            label = attrs.get("aria-label") or ""
            if "review-shorts" in cls.split():
                parent_li = next(
                    (item for item in reversed(self._stack) if item["tag"] == "li"),
                    None,
                )
                assert parent_li is not None and parent_li["link"] is not None
                self.nested_by_parent[parent_li["link"]] = (label, node["links"])
            elif label in {"Videos to review", "Videos and covers to review"}:
                self.top_links = node["links"]
            elif label == "Approved videos":
                self.approved_links = node["links"]
            elif label == "Scrapped videos":
                self.scrapped_links = node["links"]
            else:
                section = next(
                    (item for item in reversed(self._stack) if item["tag"] == "section"),
                    None,
                )
                if section is not None:
                    section["links"].extend(node["links"])
        elif tag == "section":
            self.sections.append((attrs.get("class") or "", node["heading"], node["links"]))


def _make_video(
    base: ReviewVideo,
    path: Path,
    payload: bytes,
    *,
    name: str | None = None,
) -> ReviewVideo:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return ReviewVideo(
        replace(base.media, path=path, name=name or path.name),
        receipt.sha256_file(path),
    )


def _write_short(
    parent_dir: Path,
    short_id: str,
    *,
    parent_name: str | None = "Main Episode",
    rel_media: str = "final/short.mp4",
    raw_short_json: str | None = None,
) -> Path:
    short_dir = parent_dir / "shorts" / short_id
    short_dir.mkdir(parents=True, exist_ok=True)
    (short_dir / "project.json").write_text('{"name": "short"}\n', encoding="utf-8")
    if raw_short_json is not None:
        (short_dir / "short.json").write_text(raw_short_json, encoding="utf-8")
    else:
        doc: dict[str, object] = {"schema": "yap-studio/short@1", "parent": "../.."}
        if parent_name is not None:
            doc["parent_name"] = parent_name
        (short_dir / "short.json").write_text(json.dumps(doc), encoding="utf-8")
    return short_dir / rel_media


def _fetch_list(server: ReviewServer) -> tuple[_ListStructureParser, bytes]:
    status, _, page = _in_process_request(server, "GET", "/", token="list-token")
    assert status == 200
    parser = _ListStructureParser()
    parser.feed(page.decode("utf-8"))
    return parser, page


def test_parent_final_nests_open_shorts_including_versions_and_keeps_order(
    cover_server: ReviewServer, tmp_path: Path,
) -> None:
    base = cover_server.videos[0]
    parent_dir = tmp_path / "ep-01"
    parent_dir.mkdir()
    (parent_dir / "project.json").write_text('{"name": "Episode One"}\n', encoding="utf-8")

    parent_video = _make_video(base, parent_dir / "final" / "ep-01.mp4", VIDEO + b"parent")
    short_a = _make_video(
        base,
        _write_short(parent_dir, "clip-a", parent_name="Episode One", rel_media="final/clip-a.mp4"),
        VIDEO + b"clip-a",
    )
    short_b = _make_video(
        base,
        _write_short(
            parent_dir, "clip-b", parent_name="Episode One", rel_media="versions/v2/clip-b.mp4",
        ),
        VIDEO + b"clip-b",
    )
    short_c = _make_video(
        base,
        _write_short(parent_dir, "clip-c", parent_name="Episode One", rel_media="final/clip-c.mp4"),
        VIDEO + b"clip-c",
    )
    standalone = _make_video(base, tmp_path / "loose" / "other.mp4", VIDEO + b"other")

    cover_server.videos = (short_a, parent_video, standalone, short_b, short_c)
    cover_server.list_token = "list-token"

    parser, _ = _fetch_list(cover_server)
    parent_href = f"v/2/?t={parent_video.token}#list=list-token"
    standalone_href = f"v/3/?t={standalone.token}#list=list-token"
    assert parser.top_links == [parent_href, standalone_href]
    assert parser.nested_by_parent == {
        parent_href: (
            "Shorts from Episode One",
            [
                f"v/1/?t={short_a.token}#list=list-token",
                f"v/4/?t={short_b.token}#list=list-token",
                f"v/5/?t={short_c.token}#list=list-token",
            ],
        ),
    }
    assert parser.sections == []

    # /api/list JSON stays unchanged (flat list with no shorts-only keys).
    status, _, raw_api = _in_process_request(cover_server, "GET", "/api/list", token="list-token")
    assert status == 200
    api_videos = json.loads(raw_api)["videos"]
    assert [entry["name"] for entry in api_videos] == [
        "clip-a.mp4", "ep-01.mp4", "other.mp4", "clip-b.mp4", "clip-c.mp4",
    ]
    assert set(api_videos[0]) == {
        "number", "name", "sha256", "url", "decision", "status", "cover", "cover_for",
    }


def test_orphan_shorts_render_in_shorts_group_before_covers_and_fallback_to_folder_name(
    cover_server: ReviewServer, tmp_path: Path,
) -> None:
    base = cover_server.videos[0]
    ep_a = tmp_path / "alpha-project"
    ep_b = tmp_path / "beta-folder"
    ep_a.mkdir()
    ep_b.mkdir()
    (ep_a / "project.json").write_text('{"name": "Alpha"}\n', encoding="utf-8")
    (ep_b / "project.json").write_text('{"name": "Beta"}\n', encoding="utf-8")

    short_a1 = _make_video(
        base,
        _write_short(ep_a, "s1", parent_name="Alpha Talk", rel_media="final/s1.mp4"),
        VIDEO + b"a1",
    )
    short_a2 = _make_video(
        base,
        _write_short(ep_a, "s2", parent_name="Alpha Talk", rel_media="versions/v1/s2.mp4"),
        VIDEO + b"a2",
    )
    short_b = _make_video(
        base,
        _write_short(ep_b, "s1", parent_name=None, rel_media="final/b1.mp4"),
        VIDEO + b"b1",
    )
    # A cover inside a short folder must remain in Covers, never Shorts.
    short_cover = _make_video(
        base,
        ep_a / "shorts" / "s1" / "covers" / "thumb.png",
        base.media.path.read_bytes() + b"cover",
    )

    cover_server.videos = (short_a1, short_a2, short_b, short_cover)
    cover_server.list_token = "list-token"

    parser, page = _fetch_list(cover_server)
    assert parser.top_links == []
    assert parser.nested_by_parent == {}
    assert parser.sections == [
        (
            "cover-group",
            "Covers for b1.mp4",
            [f"v/4/?t={short_cover.token}#list=list-token"],
        ),
        (
            "shorts-group",
            "Shorts: Alpha Talk",
            [
                f"v/1/?t={short_a1.token}#list=list-token",
                f"v/2/?t={short_a2.token}#list=list-token",
            ],
        ),
        (
            "shorts-group",
            "Shorts: beta-folder",
            [f"v/3/?t={short_b.token}#list=list-token"],
        ),
    ]
    assert page.index(b'<li class="review-cover-group"><section class="cover-group">') < page.index(
        b'<li class="review-shorts-group"><section class="shorts-group">'
    )


def test_approved_and_scrapped_shorts_stay_in_existing_sections(
    cover_server: ReviewServer, tmp_path: Path,
) -> None:
    base = cover_server.videos[0]
    parent_dir = tmp_path / "ep-02"
    parent_dir.mkdir()
    (parent_dir / "project.json").write_text('{"name": "Episode Two"}\n', encoding="utf-8")

    parent_video = _make_video(base, parent_dir / "final" / "ep-02.mp4", VIDEO + b"parent2")
    open_short = _make_video(
        base,
        _write_short(parent_dir, "open-s", parent_name="Episode Two", rel_media="final/open.mp4"),
        VIDEO + b"open-s",
    )
    approved_short = _make_video(
        base,
        _write_short(parent_dir, "ok-s", parent_name="Episode Two", rel_media="final/ok.mp4"),
        VIDEO + b"ok-s",
    )
    scrapped_short = _make_video(
        base,
        _write_short(parent_dir, "bad-s", parent_name="Episode Two", rel_media="final/bad.mp4"),
        VIDEO + b"bad-s",
    )

    cover_server.videos = (parent_video, open_short, approved_short, scrapped_short)
    cover_server.list_token = "list-token"
    cover_server.store.approve_media(approved_short.sha256)
    cover_server.store.scrap_media(scrapped_short.sha256)

    parser, _ = _fetch_list(cover_server)
    parent_href = f"v/1/?t={parent_video.token}#list=list-token"
    assert parser.top_links == [parent_href]
    assert parser.nested_by_parent == {
        parent_href: ("Shorts from Episode Two", [f"v/2/?t={open_short.token}#list=list-token"]),
    }
    assert parser.approved_links == [f"v/3/?t={approved_short.token}#list=list-token"]
    assert parser.scrapped_links == [f"v/4/?t={scrapped_short.token}#list=list-token"]
    assert parser.sections == []


def test_broken_short_json_renders_as_ordinary_row(
    cover_server: ReviewServer, tmp_path: Path,
) -> None:
    base = cover_server.videos[0]
    parent_dir = tmp_path / "ep-03"
    parent_dir.mkdir()
    (parent_dir / "project.json").write_text('{"name": "Episode Three"}\n', encoding="utf-8")

    parent_video = _make_video(base, parent_dir / "final" / "ep-03.mp4", VIDEO + b"parent3")
    broken_json = _make_video(
        base,
        _write_short(parent_dir, "bad-json", raw_short_json="{not valid json",
                     rel_media="final/bad-json.mp4"),
        VIDEO + b"bad-json",
    )
    missing_target = _make_video(
        base,
        _write_short(
            parent_dir,
            "missing-parent",
            raw_short_json=json.dumps({"parent": "../../does-not-exist", "parent_name": "Ghost"}),
            rel_media="final/missing.mp4",
        ),
        VIDEO + b"missing",
    )

    cover_server.videos = (parent_video, broken_json, missing_target)
    cover_server.list_token = "list-token"

    parser, _ = _fetch_list(cover_server)
    assert parser.top_links == [
        f"v/1/?t={parent_video.token}#list=list-token",
        f"v/2/?t={broken_json.token}#list=list-token",
        f"v/3/?t={missing_target.token}#list=list-token",
    ]
    assert parser.nested_by_parent == {}
    assert parser.sections == []


def test_short_parent_name_with_html_is_escaped(
    cover_server: ReviewServer, tmp_path: Path,
) -> None:
    base = cover_server.videos[0]
    nested_parent = tmp_path / "ep-html-1"
    orphan_parent = tmp_path / "ep-html-2"
    nested_parent.mkdir()
    orphan_parent.mkdir()
    (nested_parent / "project.json").write_text('{"name": "P1"}\n', encoding="utf-8")
    (orphan_parent / "project.json").write_text('{"name": "P2"}\n', encoding="utf-8")

    parent_video = _make_video(base, nested_parent / "final" / "p1.mp4", VIDEO + b"p1")
    nested_short = _make_video(
        base,
        _write_short(
            nested_parent, "s1", parent_name='Show <b>"One"</b>', rel_media="final/s1.mp4",
        ),
        VIDEO + b"s1",
    )
    orphan_short = _make_video(
        base,
        _write_short(
            orphan_parent, "s2", parent_name="Show <b>Two</b>", rel_media="final/s2.mp4",
        ),
        VIDEO + b"s2",
    )

    cover_server.videos = (parent_video, nested_short, orphan_short)
    cover_server.list_token = "list-token"

    parser, page = _fetch_list(cover_server)
    assert b"<b>" not in page
    assert b'aria-label="Shorts from Show &lt;b&gt;&quot;One&quot;&lt;/b&gt;"' in page
    assert b"<h2>Shorts: Show &lt;b&gt;Two&lt;/b&gt;</h2>" in page
    assert parser.nested_by_parent[f"v/1/?t={parent_video.token}#list=list-token"][0] == (
        'Shorts from Show <b>"One"</b>'
    )
    assert parser.sections[0][1] == "Shorts: Show <b>Two</b>"
    assert server_module._short_parent(nested_short.media.path) == (
        nested_parent.resolve(),
        'Show <b>"One"</b>',
    )

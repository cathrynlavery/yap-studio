"""Synthetic project queues with independent file decisions."""

import json
import os
import subprocess
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_review_covers import _make_cover_image
from test_review_file_decisions import (
    ROOT,
    api,
    call,
    list_page,
    listing,
    make_clip,
    stop_server,
)
from test_review_server import socket_access as socket_access

from yap_studio.cli import _prepare_review
from yap_studio.review.server import ReviewServer
from yap_studio.review.tabs import SCHEMA


@pytest.fixture
def projects(tmp_path, monkeypatch, socket_access):
    monkeypatch.setenv("YAP_STUDIO_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("YAP_STUDIO_CONFIG", str(tmp_path / "config"))
    files = []
    for name, source, colors in (
        ("First light", "testsrc2", ["teal", "coral", "navy"]),
        ("Night sky", "testsrc", ["purple", "gold", "blue"]),
    ):
        clip = make_clip(tmp_path / f"{name}.mp4", f"{source}=size=480x270:rate=30")
        Path(f"{clip}.text-hook.json").write_text(json.dumps({
            "schema": "yap-studio/text-hook@1", "source": "idea", "chosen": "Look closer",
            "ideas": ["Look closer", "Start here", "Play it back"],
        }))
        files.append(str(clip))
        for index, color in enumerate(colors, 1):
            option = tmp_path / f"{name}-cover-{index}.png"
            _make_cover_image(option, color)
            files.append(str(option))
    yield files


def serve(files, *, covers=False):
    store, videos, _ = _prepare_review(SimpleNamespace(
        media=files, covers=covers, versions=False, allow_host=[], public_base=None,
        reviewer="Sample Reviewer",
    ))
    first = videos[0]
    server = ReviewServer(first.media, first.sha256, None, store,
                          additional_videos=videos[1:], covers=covers, no_covers=not covers)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_file_hook_and_project_status(projects):
    server = serve(projects)
    try:
        assert list_page(server).count('class="review-thumbnail"') == 2
        assert api(server, 1, "GET", "/api/review")["text_hook"]["chosen"] == "Look closer"
        api(server, 1, "POST", "/api/approve", {})
        assert listing(server)["videos"][0]["status"]["state"] == "open"
        custom = "  My  own hook! "
        project = api(server, 1, "GET", "/api/review")["project"]
        body = {"state": "approved", "source": "typed", "text": custom,
                "plan_sha256": project["plan_sha256"]}
        route = "/v/1/api/text-hook"
        assert call(server, "POST", route, server.videos[1].token, body)[0] == 403
        assert call(server, "POST", route, server.token, dict(body, source="idea"))[0] == 400
        api(server, 1, "POST", "/api/text-hook", body)
        saved = api(server, 1, "GET", "/api/export.json")
        assert saved["approved"] and saved["text_hook"]["text"] == custom
        assert saved["text_hook"]["decided_at"]
        assert saved["text_hook"]["reviewer"] == "Sample Reviewer"
        assert "Cover: Open" in list_page(server)
        api(server, 4, "POST", "/api/approve", {})
        assert "Cover: option 3 picked" in list_page(server)
        assert 'href="v/5/' in list_page(server).split("Start reviewing")[0]
        for state in ("sent", "scrapped"):
            api(server, 1, "POST", "/api/text-hook", dict(body, state=state))
            assert listing(server)["videos"][0]["steps"]["Hook"]["state"] == state
        sidecar = Path(f"{projects[0]}.text-hook.json")
        plan = json.loads(sidecar.read_text())
        sidecar.write_text(json.dumps(dict(plan, chosen="Start here")))
        revised = api(server, 1, "GET", "/api/review")
        assert revised["project"]["steps"]["Hook"]["state"] == "open"
        assert revised["decision"]["approved"] and "text_hook" not in revised["decision"]
        assert "text_hook" not in api(server, 1, "GET", "/api/export.json")
        assert call(server, "POST", route, server.token, body)[0] == 409
    finally:
        stop_server(server)


@pytest.mark.skipif(not os.environ.get("YAP_STUDIO_PUPPETEER"), reason="requires Chrome")
def test_project_and_cover_browser(projects, tmp_path):
    server = serve(projects)
    covers = serve(projects[5:8], covers=True)
    covers.tabs = tmp_path / "tabs.json"
    covers.tab = "first"
    covers.tabs.write_text(json.dumps({"schema": SCHEMA, "tabs": [
        {"id": "first", "label": "Options", "waiting": 3, "url": covers.list_url},
        {"id": "second", "label": "Next set", "waiting": 1, "url": server.list_url},
    ]}))
    try:
        result = subprocess.run(
            ["node", str(ROOT / "tests/js/review-project-browser.mjs"), server.list_url,
             covers.list_url, os.environ.get("YAP_STUDIO_PROJECT_SHOTS", "")],
            capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stderr
        assert server.store.decision(server.sha256)["text_hook"]["text"] == "My  own words"
        assert server.store.decision(server.videos[4].sha256)["text_hook"]["source"] == "idea"
        assert covers.store.decision(covers.sha256)["notes_sent"]["fixes"] == 1
    finally:
        stop_server(covers)
        stop_server(server)

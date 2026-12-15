"""Tests for blur CLI, registry/MCP ops, version snapshots, changes, and lazy imports."""

from __future__ import annotations

import asyncio
import inspect
import json
import subprocess
import sys
from pathlib import Path

import pytest
from test_feedback_changes import _synthetic_manifest
from test_feedback_versions import _json, _update_cut
from test_feedback_versions import project as version_project  # noqa: F401

from yap_studio.cli import main
from yap_studio.errors import InputError
from yap_studio.feedback.changes import diff_versions
from yap_studio.feedback.versions import VersionError, load_version, load_versions, save_version
from yap_studio.project.model import Project, Take
from yap_studio.registry import REGISTRY
from yap_studio.screen_blur import reader
from yap_studio.screen_blur.reader import ImageText, TextLine
from yap_studio.screen_blur.regions import PLAN_FILE, PLAN_SCHEMA, blur_add, blur_drop, blur_list
from yap_studio.stages.timeline import ResolvedTimeline


def _fake_key(tag: str = "0") -> str:
    return "s" + "k-test-FAKE" + (tag * 24)[:24]


def _make_screen_project(
    root: Path,
    *,
    video_type: str = "screen_recording",
    shape: str = "horizontal",
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    take = root / "take1.mp4"
    take.write_bytes(b"fake-take")
    cut = root / "cut/cut.mp4"
    cut.parent.mkdir(parents=True, exist_ok=True)
    cut.write_bytes(b"fake-cut")
    project = Project(
        name="demo",
        takes=(Take(id="t1", path="take1.mp4"),),
        video_type=video_type,
        shape=shape,
    )
    (root / "project.json").write_text(
        json.dumps(project.to_dict(), indent=2) + "\n", encoding="utf-8"
    )
    return root


def test_cli_blur_list_add_drop_json_and_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(reader, "unavailable_reason", lambda: None)

    root = _make_screen_project(tmp_path / "proj")
    secret = _fake_key("9")

    def fake_read_video(
        path: Path | str, *, start_s: float = 0.0, end_s: float | None = None, every: float = 0.5
    ) -> list[tuple[float, ImageText]]:
        del path, start_s, end_s, every
        line = TextLine(secret, 0.99, (0.1, 0.2, 0.3, 0.05))
        return [
            (0.0, ImageText(1920, 1080, ())),
            (1.0, ImageText(1920, 1080, (line,))),
            (1.5, ImageText(1920, 1080, ())),
        ]

    monkeypatch.setattr(reader, "read_video", fake_read_video)
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: ResolvedTimeline((), (), (), 300, 0),
    )

    assert main(["blur", "list", str(root), "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert secret not in captured.out
    listed = json.loads(captured.out)
    assert listed["schema"] == "yap-studio/screen-blur-list@1"
    assert listed["measured"] is True
    assert listed["reason"] is None
    assert len(listed["regions"]) == 1
    region = listed["regions"][0]
    assert region["source"] == "cut"
    assert region["video_s"] == pytest.approx([1.0 - 1 / 30, 1.5 + 1 / 30], abs=1e-5)
    assert region["dropped"] is False

    assert main(["blur", "list", str(root)]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    assert secret not in captured.out
    assert region["id"] in captured.out
    assert "cut" in captured.out
    assert region["kind"] in captured.out
    assert "0.97-1.53s" in captured.out
    assert "box=" in captured.out

    assert main([
        "blur", "add", str(root),
        "--start", "1.5", "--end", "3.0", "--box", "100", "200", "300", "80", "--json",
    ]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    added = json.loads(captured.out)
    assert added["schema"] == PLAN_SCHEMA
    assert added["added"] == [
        {"id": "add-1", "start_s": 1.5, "end_s": 3.0, "box": [100, 200, 300, 80]}
    ]
    assert "yap-studio run" in added["next"]

    assert main([
        "blur", "add", str(root),
        "--start", "4.0", "--end", "5.25", "--box", "10", "20", "40", "24",
    ]) == 0
    captured = capsys.readouterr()
    assert "Added add-2" in captured.out
    assert "4.00-5.25s" in captured.out
    assert "box=10,20,40,24px" in captured.out
    assert "next: Run yap-studio run" in captured.err

    assert main(["blur", "drop", str(root), region["id"], "--json"]) == 0
    captured = capsys.readouterr()
    assert captured.err == ""
    dropped = json.loads(captured.out)
    assert dropped["dropped"] == [
        {"id": region["id"], "text_sha256": region["text_sha256"]}
    ]
    assert secret not in captured.out

    assert main(["blur", "drop", str(root), "add-1"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "Dropped add-1\n"
    assert "next: Run yap-studio run" in captured.err

    assert main(["blur", "list", str(root)]) == 0
    captured = capsys.readouterr()
    assert f"{region['id']}  cut" in captured.out
    assert "[dropped]" in captured.out
    assert "add-2  manual  manual  4.00-5.25s  box=10,20,40,24px" in captured.out
    assert "add-1" not in captured.out
    assert secret not in captured.out


def test_cli_blur_unmeasured_and_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = _make_screen_project(tmp_path / "proj")
    monkeypatch.setattr(
        "yap_studio.project.status.ProjectContext.resolved_timeline",
        lambda self, **kwargs: ResolvedTimeline((), (), (), 120, 0),
    )

    assert main(["blur", "list", str(root), "--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["measured"] is False
    assert payload["reason"] == "screen text is not read in tests"
    assert payload["regions"] == []

    assert main(["blur", "list", str(root)]) == 0
    captured = capsys.readouterr()
    assert captured.out == "No blur regions.\n"
    assert "Screen text not read: screen text is not read in tests" in captured.err

    assert main(["blur", "list", str(tmp_path / "missing"), "--json"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert json.loads(captured.err)["error"]["code"] == "invalid_input"

    assert main(["blur", "drop", str(root), "add-99"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err

    assert main([
        "blur", "add", str(root), "--start", "2.0", "--end", "1.0", "--box", "0", "0", "10", "10",
    ]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "error:" in captured.err


_BLUR_SPECS = (
    (
        "blur_list",
        blur_list,
        ["project"],
        "Reads the project and its pictures; reads screen text on this Mac (cached). "
        "Writes nothing.",
    ),
    (
        "blur_add",
        blur_add,
        ["project", "start_s", "end_s", "x", "y", "width", "height"],
        "Writes plans/screen-blur.json.",
    ),
    (
        "blur_drop",
        blur_drop,
        ["project", "id"],
        "Writes plans/screen-blur.json.",
    ),
)


def test_registry_exposes_blur_ops_at_end(tmp_path: Path) -> None:
    assert list(REGISTRY)[-3:] == ["blur_list", "blur_add", "blur_drop"]
    for name, fn, required, side_effects in _BLUR_SPECS:
        op = REGISTRY[name]
        assert op.fn is fn
        assert op.summary == (inspect.getdoc(fn) or "").splitlines()[0]
        assert op.side_effects == side_effects
        schema = op.input_schema()
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["required"] == required
        assert list(schema["properties"]) == list(inspect.signature(fn).parameters)
        assert all(prop.get("description") for prop in schema["properties"].values())

    root = _make_screen_project(tmp_path / "mcp-proj")
    added = REGISTRY["blur_add"].call({
        "project": str(root),
        "start_s": 0.5,
        "end_s": 2.0,
        "x": 20,
        "y": 30,
        "width": 100,
        "height": 40,
    })
    assert [item["id"] for item in added["added"]] == ["add-1"]
    dropped = REGISTRY["blur_drop"].call({"project": str(root), "id": "add-1"})
    assert dropped["added"] == []


def test_mcp_exposes_blur_ops_at_end() -> None:
    pytest.importorskip("mcp")
    from mcp.shared.memory import create_connected_server_and_client_session

    from yap_studio.mcp_server import build_server

    async def list_tools():
        async with create_connected_server_and_client_session(build_server()) as client:
            return await client.list_tools()

    listed = asyncio.run(list_tools())
    names = [tool.name for tool in listed.tools]
    assert names == list(REGISTRY)
    assert names[-3:] == ["blur_list", "blur_add", "blur_drop"]
    by_name = {tool.name: tool for tool in listed.tools}
    for name, fn, _, _ in _BLUR_SPECS:
        assert set(by_name[name].inputSchema["properties"]) == set(inspect.signature(fn).parameters)


def test_versions_snapshot_screen_blur_and_manifest_validation(
    version_project: Path,  # noqa: F811
) -> None:
    root = version_project

    v1 = save_version(root)
    assert "screen_blur" not in v1.snapshots
    v1_doc = json.loads((v1.path / "manifest.json").read_text(encoding="utf-8"))
    assert "screen_blur" not in v1_doc["snapshots"]

    box_entry = {"id": "add-1", "start_s": 1.0, "end_s": 2.0, "box": [10, 20, 100, 40]}
    _json(root / PLAN_FILE, {
        "schema": PLAN_SCHEMA,
        "added": [box_entry],
        "dropped": [{"id": "sb-12345678", "text_sha256": "a" * 64}],
    })
    _update_cut(root, label="v2 blur")
    v2 = save_version(root)
    expected_snapshot = {
        "added": [box_entry],
        "dropped": ["sb-12345678"],
    }
    assert v2.snapshots["screen_blur"] == expected_snapshot
    loaded = load_versions(root)
    assert loaded[1].snapshots["screen_blur"] == expected_snapshot

    manifest_path = v2.path / "manifest.json"
    original = manifest_path.read_text(encoding="utf-8")
    bad_snapshots: list[object] = [
        None,
        {"added": [], "dropped": [], "extra": []},
        {"added": ["add-1"], "dropped": []},
        {"added": [{**box_entry, "id": "add-0"}], "dropped": []},
        {"added": [box_entry, {**box_entry, "start_s": 3.0, "end_s": 4.0}], "dropped": []},
        {"added": [{**box_entry, "start_s": -1.0}], "dropped": []},
        {"added": [{**box_entry, "end_s": 1.0}], "dropped": []},
        {"added": [{**box_entry, "start_s": True}], "dropped": []},
        {"added": [{**box_entry, "box": [10, 20, 100]}], "dropped": []},
        {"added": [{**box_entry, "box": [10.5, 20, 100, 40]}], "dropped": []},
        {"added": [{**box_entry, "box": [True, 20, 100, 40]}], "dropped": []},
        {"added": [{**box_entry, "box": [-1, 20, 100, 40]}], "dropped": []},
        {"added": [{**box_entry, "box": [10, 20, 7, 40]}], "dropped": []},
        {"added": [], "dropped": ["sb-short"]},
        {"added": [], "dropped": ["sb-12345678", "sb-12345678"]},
    ]
    for bad in bad_snapshots:
        doc = json.loads(original)
        doc["snapshots"]["screen_blur"] = bad
        _json(manifest_path, doc)
        with pytest.raises(InputError):
            load_version(root, "v2")
    manifest_path.write_text(original, encoding="utf-8")
    assert load_version(root, "v2").snapshots["screen_blur"]["added"] == [box_entry]

    (root / PLAN_FILE).write_text("{broken", encoding="utf-8")
    _update_cut(root, label="v3 broken plan")
    with pytest.raises(VersionError, match="Cannot save screen blur snapshot"):
        save_version(root)


def test_changes_reports_screen_blur_diffs(
    tmp_path: Path,
    version_project: Path,  # noqa: F811
) -> None:
    def manifest_with(version_id: str, blur: object) -> object:
        manifest = _synthetic_manifest(tmp_path / version_id, version_id)
        if blur is not None:
            manifest.snapshots["screen_blur"] = blur
        return manifest

    box1 = {"id": "add-1", "start_s": 0.5, "end_s": 1.5, "box": [10, 20, 100, 40]}
    box2 = {"id": "add-2", "start_s": 2.0, "end_s": 3.0, "box": [50, 60, 120, 40]}

    v_missing = manifest_with("v1", None)
    v_missing_2 = manifest_with("v2", None)
    v_empty = manifest_with("v2", {"added": [], "dropped": []})
    assert diff_versions(v_missing, v_missing_2) == []
    assert diff_versions(v_missing, v_empty) == []
    assert diff_versions(v_empty, v_missing) == []

    v_same_order = manifest_with(
        "v1", {"added": [box1, box2], "dropped": ["sb-11111111"]}
    )
    v_reordered = manifest_with(
        "v2", {"added": [box2, box1], "dropped": ["sb-11111111"]}
    )
    assert diff_versions(v_same_order, v_reordered) == []

    v_add = manifest_with("v2", {"added": [box1], "dropped": []})
    changes_first_plan = diff_versions(v_missing, v_add)
    assert len(changes_first_plan) == 1
    assert changes_first_plan[0]["kind"] == "screen_blur"
    assert changes_first_plan[0]["text"] == "Blur boxes: 1 added"
    changes_add = diff_versions(v_empty, v_add)
    assert len(changes_add) == 1
    assert changes_add[0]["kind"] == "screen_blur"
    assert changes_add[0]["text"] == "Blur boxes: 1 added"

    # Reusing add-1 with different coordinates or times reports a blur box change.
    v_moved_box = manifest_with(
        "v2",
        {"added": [{**box1, "box": [200, 300, 100, 40]}], "dropped": []},
    )
    assert [c["text"] for c in diff_versions(v_add, v_moved_box)] == [
        "Blur boxes: 1 added, 1 dropped"
    ]
    v_retimed_box = manifest_with(
        "v2",
        {"added": [{**box1, "end_s": 2.5}], "dropped": []},
    )
    assert [c["text"] for c in diff_versions(v_add, v_retimed_box)] == [
        "Blur boxes: 1 added, 1 dropped"
    ]

    v_drop_sb = manifest_with("v2", {"added": [], "dropped": ["sb-aaaaaaaa"]})
    changes_drop_sb = diff_versions(v_empty, v_drop_sb)
    assert [c["text"] for c in changes_drop_sb] == ["Blur boxes: 1 dropped"]

    changes_drop_add = diff_versions(v_add, v_empty)
    assert [c["text"] for c in changes_drop_add] == ["Blur boxes: 1 dropped"]

    v_both_old = manifest_with("v1", {"added": [box1], "dropped": ["sb-aaaaaaaa"]})
    v_both_new = manifest_with(
        "v2", {"added": [box1, box2], "dropped": ["sb-aaaaaaaa", "sb-bbbbbbbb"]}
    )
    changes_both = diff_versions(v_both_old, v_both_new)
    assert [c["text"] for c in changes_both] == ["Blur boxes: 1 added, 1 dropped"]

    # End-to-end: v1 has add-1 at one place; dropping it and re-adding add-1 elsewhere for v2
    # reports the blur boxes changed even though the id add-1 was reused.
    root = version_project
    blur_add(str(root), 0.5, 1.5, 10, 20, 100, 40)
    v1 = save_version(root)
    assert v1.snapshots["screen_blur"]["added"] == [
        {"id": "add-1", "start_s": 0.5, "end_s": 1.5, "box": [10, 20, 100, 40]}
    ]
    blur_drop(str(root), "add-1")
    blur_add(str(root), 2.0, 3.5, 200, 300, 120, 50)
    _update_cut(root, label="v2 moved manual blur")
    v2 = save_version(root)
    assert v2.snapshots["screen_blur"]["added"] == [
        {"id": "add-1", "start_s": 2.0, "end_s": 3.5, "box": [200, 300, 120, 50]}
    ]
    assert v2.changes is not None
    blur_lines = [item for item in v2.changes if item["kind"] == "screen_blur"]
    assert [item["text"] for item in blur_lines] == ["Blur boxes: 1 added, 1 dropped"]
    assert [item["text"] for item in diff_versions(v1, v2) if item["kind"] == "screen_blur"] == [
        "Blur boxes: 1 added, 1 dropped"
    ]


def test_cli_parser_and_command_stay_lazy() -> None:
    cmd_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "import yap_studio.screen_blur.command\n"
            "for forbidden in (\n"
            "    'numpy', 'yap_studio.stages', 'yap_studio.feedback',\n"
            "    'yap_studio.screen_blur.regions', 'yap_studio.screen_blur.reader',\n"
            "    'yap_studio.screen_blur.patterns',\n"
            "):\n"
            "    assert forbidden not in sys.modules, forbidden\n",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cmd_check.returncode == 0, cmd_check.stderr

    cli_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys\n"
            "from yap_studio.cli import _parser\n"
            "parser = _parser()\n"
            "a = parser.parse_args(['blur', 'list', 'proj', '--json'])\n"
            "assert a.blur_command == 'list' and a.directory == 'proj' and a.json\n"
            "b = parser.parse_args([\n"
            "    'blur', 'add', 'proj', '--start', '1.5', '--end', '3',\n"
            "    '--box', '1', '2', '8', '9',\n"
            "])\n"
            "assert b.blur_command == 'add' and b.start_s == 1.5 and b.end_s == 3.0\n"
            "assert b.box == [1, 2, 8, 9]\n"
            "c = parser.parse_args(['blur', 'drop', 'proj', 'add-1'])\n"
            "assert c.blur_command == 'drop' and c.directory == 'proj' and c.id == 'add-1'\n"
            "for forbidden in (\n"
            "    'yap_studio.screen_blur.regions', 'yap_studio.screen_blur.reader',\n"
            "    'yap_studio.feedback.apply', 'yap_studio.feedback.edits',\n"
            "    'yap_studio.feedback.batch', 'yap_studio.feedback.keeps',\n"
            "    'yap_studio.feedback.versions', 'yap_studio.feedback.removed',\n"
            "    'yap_studio.feedback.outline', 'yap_studio.feedback.changes',\n"
            "):\n"
            "    assert forbidden not in sys.modules, forbidden\n",
        ],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert cli_check.returncode == 0, cli_check.stderr

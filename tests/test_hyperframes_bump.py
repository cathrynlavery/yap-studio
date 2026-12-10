"""The HyperFrames pin bump, tested on temporary copies with npm replaced by a stub."""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from yap_studio.errors import ValidationError, YapError
from yap_studio.hf_registry import triage

ROOT = Path(__file__).parents[1]
LOCK = "src/yap_studio/render/renderer-lock/package-lock.json"
CATALOG = "src/yap_studio/hf_registry/catalog.json"
TRIAGE = "src/yap_studio/hf_registry/triage.json"
COMMIT = "b" * 40
pytestmark = pytest.mark.usefixtures("_no_real_node")


def _load(root: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Load the copied script with its sibling release helpers importable."""
    monkeypatch.syspath_prepend(str(root / "scripts"))
    spec = importlib.util.spec_from_file_location(
        "hyperframes_bump_fixture", root / "scripts" / "bump_hyperframes.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def triage_records() -> dict:
    records = {}
    for name in ("sample-helper", "changed-helper", "added-helper"):
        main = f"compositions/components/{name}.html"
        records[name] = {
            "type": "component", "use": "helper", "reason": "A synthetic script-only helper.",
            "entry": {"type": "component", "main": main,
                      "upstream_path": f"registry/components/{name}/{name}.html",
                      "files": {main: _digest(_content(name))}},
            "check": {"status": "pending", "detail": ""},
        }
    records["sample-example"] = {"type": "example", "use": "none", "reason": "An example."}
    return records


@pytest.fixture
def bump_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, triage_records: dict,
) -> tuple[Path, ModuleType]:
    """Copy every pinned file so a bump cannot change the real checkout."""
    module = _load(ROOT, monkeypatch)
    files = [*module.PINS, "CHANGELOG.md", LOCK, CATALOG, TRIAGE, "NOTICE",
             "scripts/bump_hyperframes.py", "scripts/bump_version.py"]
    if (ROOT / module.CHANGE_NOTE).exists():
        files.append(module.CHANGE_NOTE)
    for relative in files:
        target = tmp_path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / relative, target)
    source = tmp_path / CATALOG
    data = json.loads(source.read_text(encoding="utf-8"))
    for name, entry in data["items"].items():
        entry["files"] = {entry["main"]: _digest(_content(name))}
    data["notes"] = {"version": data["hyperframes_version"], "commit": data["registry"]["commit"]}
    source.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    module = _load(tmp_path, monkeypatch)

    def run_git(args: list[str], cwd: Path) -> str:
        version = _next(module.pinned_version(tmp_path))
        assert args == ["ls-remote", "https://github.com/heygen-com/hyperframes",
                        f"refs/tags/v{version}", f"refs/tags/v{version}^{{}}"]
        assert cwd == tmp_path
        return f"{'a' * 40}\trefs/tags/v{version}\n{COMMIT}\trefs/tags/v{version}^{{}}\n"

    monkeypatch.setattr(module, "run_git", run_git)

    def survey(url, *, executable, work, home, timeout_s):
        assert url == f"https://raw.githubusercontent.com/heygen-com/hyperframes/{COMMIT}/registry"
        renderer = executable.parents[2]
        assert renderer.name == "renderer" and not renderer.is_relative_to(tmp_path)
        assert executable == renderer / "node_modules/.bin/hyperframes" and executable.is_file()
        assert work.is_relative_to(renderer.parent) and work != renderer.parent
        assert home == renderer.parent / "home" and home.is_dir()
        assert timeout_s == 300
        return copy.deepcopy(triage_records)

    monkeypatch.setattr(triage, "survey", survey)
    return tmp_path, module


def _content(name: str) -> str:
    return f"<!-- hyperframes-registry-item: {name} -->\n<div>{name}</div>\n"


def _digest(content: str) -> str:
    return hashlib.sha256(content.encode()).hexdigest()


def _next(version: str) -> str:
    """Choose the next patch without coupling the test to a particular pin."""
    major, minor, patch = version.split(".")
    return f"{major}.{minor}.{int(patch) + 1}"


def _snapshot(root: Path, module: ModuleType) -> dict[str, str | None]:
    """Read every file a bump may write."""
    snapshot = {relative: (root / relative).read_bytes().decode("utf-8")
                for relative in [*module.PINS, "CHANGELOG.md", LOCK, CATALOG, TRIAGE, "NOTICE"]}
    note = root / module.CHANGE_NOTE
    snapshot[module.CHANGE_NOTE] = note.read_bytes().decode("utf-8") if note.exists() else None
    return snapshot


def _stub_npm(module: ModuleType, monkeypatch: pytest.MonkeyPatch, new: str, *,
              npm: str = "11.6.0", integrity: str = "sha512-fixture",
              payloads: dict[str, dict[str, str]] | None = None,
              failure: str | None = None) -> list[list[str]]:
    """Answer npm calls from memory and lock the requested version on install."""
    calls: list[list[str]] = []

    def run(args: list[str], cwd: Path) -> str:
        calls.append(args)
        if args == ["--version"]:
            return npm + "\n"
        if args[0] == "install":
            lock_path = cwd / "package-lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            lock["packages"]["node_modules/hyperframes"].update(
                version=new, integrity="sha512-fixture")
            lock_path.write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")
            return ""
        if args[:2] == ["view", f"hyperframes@{new}"]:
            return json.dumps(integrity)
        if args[0] == "ci":
            assert args == ["ci", "--ignore-scripts", "--no-audit", "--no-fund"]
            assert not cwd.is_relative_to(module.ROOT)
            manifest = json.loads((cwd / "package.json").read_text(encoding="utf-8"))
            assert manifest["dependencies"]["hyperframes"] == new
            lock = json.loads((cwd / "package-lock.json").read_text(encoding="utf-8"))
            assert lock["packages"]["node_modules/hyperframes"]["version"] == new
            if failure == "ci":
                raise subprocess.CalledProcessError(1, ["npm", *args], stderr="fixture ci failed")
            data = json.loads((module.ROOT / CATALOG).read_text(encoding="utf-8"))
            contents = payloads if payloads is not None else {
                name: {entry["main"]: _content(name)} for name, entry in data["items"].items()
            }
            executable = cwd / "node_modules/.bin/hyperframes"
            executable.parent.mkdir(parents=True)
            executable.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\nfrom pathlib import Path\n"
                "name = sys.argv[2]\nstaging = Path(sys.argv[4])\n"
                "assert sys.argv[1:] == ['add', name, '--dir', str(staging), "
                "'--json', '--no-clipboard']\n"
                f"temporary = Path({str(cwd.parent)!r})\n"
                "for key in ['HOME', 'HYPERFRAMES_HISTORY_ROOT']:\n"
                "    folder = Path(os.environ[key])\n"
                "    assert folder.is_relative_to(temporary) and folder.is_dir()\n"
                "assert os.environ['HYPERFRAMES_NO_TELEMETRY'] == '1'\n"
                "assert os.environ.get('CI') == '1'\n"
                "config = json.loads((staging / 'hyperframes.json').read_text())\n"
                f"assert config == {{'registry': 'https://raw.githubusercontent.com/"
                f"heygen-com/hyperframes/{COMMIT}/registry', 'paths': {{'blocks': 'compositions', "
                "'components': 'compositions/components', 'assets': 'assets'}}\n"
                f"payloads = {contents!r}\nwritten = []\n"
                "for relative, content in payloads[name].items():\n"
                "    target = staging / relative\n"
                "    target.parent.mkdir(parents=True, exist_ok=True)\n"
                "    target.write_text(content)\n    written.append(str(target))\n"
                f"ok = not ({failure == 'add'!r} and name == {list(contents)[-1]!r})\n"
                "print(json.dumps({'ok': ok, 'written': written, 'error': 'fixture add failed'}))\n"
                "sys.exit(0 if ok else 7)\n",
                encoding="utf-8",
            )
            executable.chmod(0o755)
            return ""
        raise AssertionError(f"unexpected npm call {args}")

    monkeypatch.setattr(module, "run_npm", run)
    return calls


def test_bump_moves_every_pin_and_reports_lock_changes(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each pin changes once, nothing else in its file changes, and the lock is verified."""
    root, module = bump_copy
    current = module.pinned_version(root)
    new = _next(current)
    # A pin line left under Unreleased stays put: the bump never edits CHANGELOG.md.
    changelog = root / "CHANGELOG.md"
    changelog.write_text(changelog.read_text(encoding="utf-8").replace(
        "## Unreleased\n\n", f"## Unreleased\n\n- Pin the renderer to HyperFrames {current}.\n", 1,
    ), encoding="utf-8")
    before = _snapshot(root, module)
    assert f"- Pin the renderer to HyperFrames {current}.\n" in before["CHANGELOG.md"]
    calls = _stub_npm(module, monkeypatch, new)
    result = module.bump(root, new)
    entries = json.loads(before[CATALOG])["items"]
    assert result == {"current": current, "new": new, "changed": True,
                      "lock_changes": [f"hyperframes {current} -> {new}"],
                      "registry": {"commit": COMMIT, "changed": [], "unchanged": list(entries)},
                      "triage": {"items": 4, "usable": 3,
                                 "pending": ["added-helper", "changed-helper", "sample-helper"]}}
    assert calls[1][:2] == ["install", "--package-lock-only"]
    assert "--ignore-scripts" in calls[1]
    for relative, pattern in module.PINS.items():
        old = re.search(pattern.format(v=re.escape(current)), before[relative])
        assert old is not None
        expected = before[relative].replace(old[0], old[0].replace(current, new), 1)
        assert (root / relative).read_text(encoding="utf-8") == expected
    assert changelog.read_bytes().decode("utf-8") == before["CHANGELOG.md"]
    pin = "- Pin the renderer to HyperFrames "
    note = (root / module.CHANGE_NOTE).read_text(encoding="utf-8")
    assert note.count(pin) == 1
    assert f"{pin}{new}" in note
    assert f"{pin}{current}" not in note
    from bump_version import change_notes

    assert [(path, kind) for path, kind, _ in change_notes(root)] == [
        (root / module.CHANGE_NOTE, "dependencies"),
    ]
    assert module.pinned_version(root) == new
    assert calls[-1] == ["ci", "--ignore-scripts", "--no-audit", "--no-fund"]
    data = json.loads(before[CATALOG])
    expected = before[CATALOG]
    for key, old, updated in [
        ("hyperframes_version", current, new),
        ("tag", f"v{current}", f"v{new}"),
        ("commit", data["registry"]["commit"], COMMIT),
        ("url", data["registry"]["url"],
         f"https://raw.githubusercontent.com/heygen-com/hyperframes/{COMMIT}/registry"),
    ]:
        expected = expected.replace(f'"{key}": "{old}"', f'"{key}": "{updated}"', 1)
    assert (root / CATALOG).read_text(encoding="utf-8") == expected


def test_bump_to_the_pinned_version_changes_nothing(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An up-to-date pin writes no file and never calls npm."""
    root, module = bump_copy
    current = module.pinned_version(root)
    before = _snapshot(root, module)
    calls = _stub_npm(module, monkeypatch, current)
    assert module.bump(root, current)["changed"] is False
    assert calls == []
    assert _snapshot(root, module) == before


@pytest.mark.parametrize("registry_only", [False, True])
def test_bump_updates_only_the_registry_notice_commit(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch, registry_only: bool,
) -> None:
    root, module = bump_copy
    current = module.pinned_version(root)
    new = current if registry_only else _next(current)
    notice = root / "NOTICE"
    original = notice.read_bytes().replace(b"\n", b"\r\n")
    old = re.search(rb"(?m)^at commit ([0-9a-f]{40})\b", original)[1]
    original = b"Unrelated at commit " + old + b".\r\n\r\n" + original
    notice.write_bytes(original)
    target = re.search(rb"(?m)^at commit ([0-9a-f]{40})\b", original)
    expected = original[:target.start(1)] + COMMIT.encode() + original[target.end(1):]
    before = _snapshot(root, module)
    _stub_npm(module, monkeypatch, new)
    if registry_only:
        monkeypatch.setattr(module, "run_git", lambda args, cwd: f"{COMMIT}\trefs/tags/v{new}\n")
    assert module.bump(root, new, registry_only=registry_only)["changed"] is True
    assert json.loads((root / CATALOG).read_text())["registry"]["commit"] == COMMIT
    assert notice.read_bytes() == expected
    if registry_only:
        after = _snapshot(root, module)
        for relative, content in before.items():
            if relative not in {CATALOG, TRIAGE, "NOTICE"}:
                assert after[relative] == content


@pytest.mark.parametrize("registry_only", [False, True])
@pytest.mark.parametrize("occurrences", [0, 2])
def test_bump_refuses_missing_or_duplicate_notice_sentence_and_restores_every_file(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
    registry_only: bool, occurrences: int,
) -> None:
    root, module = bump_copy
    notice = root / "NOTICE"
    original = notice.read_bytes()
    prefix = b"Setup downloads the HyperFrames registry items"
    paragraph = next(part for part in original.split(b"\n\n") if part.startswith(prefix))
    if occurrences == 0:
        malformed = original.replace(prefix, b"Setup downloads other items")
    else:
        malformed = original.replace(paragraph, paragraph + b"\n\n" + paragraph)
    notice.write_bytes(malformed)
    before = _snapshot(root, module)
    current = module.pinned_version(root)
    new = current if registry_only else _next(current)
    _stub_npm(module, monkeypatch, new)
    if registry_only:
        monkeypatch.setattr(module, "run_git", lambda args, cwd: f"{COMMIT}\trefs/tags/v{new}\n")
    with pytest.raises(YapError, match="NOTICE.*files were restored") as caught:
        module.bump(root, new, registry_only=registry_only)
    assert isinstance(caught.value.__cause__, ValidationError)
    assert _snapshot(root, module) == before


def test_bump_refuses_an_older_release(bump_copy: tuple[Path, ModuleType]) -> None:
    """A downgrade is refused before any file is read for writing."""
    root, module = bump_copy
    with pytest.raises(YapError, match="older than the pinned"):
        module.bump(root, "0.0.1")


def test_bump_refuses_npm_10_before_writing(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An npm that drops libc fields is refused with the install command."""
    root, module = bump_copy
    before = _snapshot(root, module)
    _stub_npm(module, monkeypatch, _next(module.pinned_version(root)), npm="10.9.8")
    with pytest.raises(YapError) as caught:
        module.bump(root, _next(module.pinned_version(root)))
    assert "npm install -g npm@11" in caught.value.suggested_action
    assert _snapshot(root, module) == before


def test_bump_restores_files_when_a_pin_moved(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A pin that no longer matches stops the bump and leaves every file as it was."""
    root, module = bump_copy
    current = module.pinned_version(root)
    moved = root / "tests/test_studio_export.py"
    moved.write_text(moved.read_text(encoding="utf-8").replace(
        f'.version == "{current}"', f'.version  == "{current}"'), encoding="utf-8")
    before = _snapshot(root, module)
    _stub_npm(module, monkeypatch, _next(current))
    with pytest.raises(YapError, match="files were restored"):
        module.bump(root, _next(current))
    assert _snapshot(root, module) == before


@pytest.mark.parametrize("note_exists", [False, True])
def test_bump_restores_files_when_the_lock_does_not_match_npm(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch, note_exists: bool,
) -> None:
    """A lock whose integrity differs from the registry is rolled back with the pins."""
    root, module = bump_copy
    note = root / module.CHANGE_NOTE
    original_note = (
        f"- Pin the renderer to HyperFrames {module.pinned_version(root)} (creator words).\r\n\r\n"
    ).encode()
    if note_exists:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_bytes(original_note)
    else:
        note.unlink(missing_ok=True)
    before = _snapshot(root, module)
    new = _next(module.pinned_version(root))
    _stub_npm(module, monkeypatch, new, integrity="sha512-other")
    with pytest.raises(YapError, match="does not match npm"):
        module.bump(root, new)
    assert _snapshot(root, module) == before
    if note_exists:
        assert note.read_bytes() == original_note
    else:
        assert not note.exists()


@pytest.mark.parametrize("change", ["hash", "add", "remove"])
def test_bump_refreshes_changed_item_files(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    """Changed bytes and added or removed files update only the affected item."""
    root, module = bump_copy
    source = root / CATALOG
    data = json.loads(source.read_text(encoding="utf-8"))
    name = next(iter(data["items"]))
    entry = data["items"][name]
    extra = "assets/extra.txt"
    if change == "remove":
        entry["files"][extra] = _digest("removed")
    # Keep unrelated metadata even when it repeats a hash being changed.
    entry["note"] = entry["files"][entry["main"]]
    before_text = (json.dumps(data, indent=2) + "\n").replace(
        '"files": {', '"files" :  {',
    ).replace('"status": "pilot"', '"status" :    "pilot"')
    source.write_text(before_text, encoding="utf-8")
    payloads = {
        key: {item["main"]: _content(key)} for key, item in data["items"].items()
    }
    if change == "hash":
        payloads[name][entry["main"]] += "changed\n"
    elif change == "add":
        payloads[name][extra] = "added\n"
    new = _next(module.pinned_version(root))
    _stub_npm(module, monkeypatch, new, payloads=payloads)
    result = module.bump(root, new)
    updated = json.loads(source.read_text(encoding="utf-8"))
    assert result["registry"] == {
        "commit": COMMIT, "changed": [name], "unchanged": list(data["items"])[1:],
    }
    expected = {relative: _digest(content) for relative, content in payloads[name].items()}
    assert updated["items"][name] == {**entry, "files": expected}
    assert list(updated["items"].values())[1:] == list(data["items"].values())[1:]
    if change == "hash":
        current = data["hyperframes_version"]
        expected_text = before_text.replace(
            f'"hyperframes_version": "{current}"', f'"hyperframes_version": "{new}"',
        ).replace(f'"tag": "v{current}"', f'"tag": "v{new}"').replace(
            f'"commit": "{data["registry"]["commit"]}"', f'"commit": "{COMMIT}"', 1,
        ).replace(data["registry"]["url"],
                  f"https://raw.githubusercontent.com/heygen-com/hyperframes/{COMMIT}/registry")
        expected_text = expected_text.replace(
            f'"{entry["main"]}": "{entry["files"][entry["main"]]}"',
            f'"{entry["main"]}": "{expected[entry["main"]]}"',
        )
        assert source.read_text(encoding="utf-8") == expected_text


@pytest.mark.parametrize("registry_only", [False, True])
@pytest.mark.parametrize("status", ["pass", "fail"])
def test_bump_writes_triage_and_keeps_only_unchanged_completed_checks(
    bump_copy, monkeypatch, triage_records, registry_only, status,
):
    root, module = bump_copy
    current = module.pinned_version(root)
    previous = copy.deepcopy(triage_records)
    check = {"status": status, "detail": "An earlier synthetic render."}
    previous["sample-helper"]["check"] = check
    previous["changed-helper"]["check"] = check
    entry = previous["changed-helper"]["entry"]
    entry["files"][entry["main"]] = _digest("Earlier synthetic helper.")
    del previous["added-helper"]
    target = root / TRIAGE
    target.write_text(triage.dumps(triage.document(
        previous, commit="a" * 40, version=current,
    )), encoding="utf-8")
    new = current if registry_only else _next(current)
    _stub_npm(module, monkeypatch, new)
    if registry_only:
        monkeypatch.setattr(module, "run_git", lambda args, cwd: f"{COMMIT}\trefs/tags/v{new}\n")
    result = module.bump(root, new, registry_only=registry_only)
    expected = copy.deepcopy(triage_records)
    expected["sample-helper"]["check"] = check
    assert json.loads(target.read_text(encoding="utf-8")) == triage.document(
        expected, commit=COMMIT, version=new,
    )
    assert result["triage"] == {"items": 4, "usable": 3,
                                "pending": ["added-helper", "changed-helper"]}


@pytest.mark.parametrize("registry_only", [False, True])
def test_survey_failure_restores_every_file(bump_copy, monkeypatch, registry_only):
    root, module = bump_copy
    target = root / TRIAGE
    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    before = _snapshot(root, module)
    current = module.pinned_version(root)
    new = current if registry_only else _next(current)
    _stub_npm(module, monkeypatch, new)
    if registry_only:
        monkeypatch.setattr(module, "run_git", lambda args, cwd: f"{COMMIT}\trefs/tags/v{new}\n")
    survey = triage.survey

    def fail(*args, **kwargs):
        survey(*args, **kwargs)
        target.write_bytes(b"Partial synthetic triage.\n")
        raise ValidationError("registry", "fixture survey failed")

    monkeypatch.setattr(triage, "survey", fail)
    with pytest.raises(YapError, match="fixture survey failed.*files were restored"):
        module.bump(root, new, registry_only=registry_only)
    assert _snapshot(root, module) == before


@pytest.mark.parametrize("failure", ["tag", "ci", "add"])
def test_registry_failure_restores_every_file(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    """Registry failures restore the catalog as well as pins, lock and change note."""
    root, module = bump_copy
    before = _snapshot(root, module)
    new = _next(module.pinned_version(root))
    _stub_npm(module, monkeypatch, new, failure=failure)
    if failure == "tag":
        monkeypatch.setattr(module, "run_git", lambda args, cwd: "")
    with pytest.raises(YapError, match={
        "tag": f"tag v{new}", "ci": "npm.*ci", "add": "fixture add failed",
    }[failure]) as caught:
        module.bump(root, new)
    assert caught.value.suggested_action
    if failure == "tag":
        assert "tag" in caught.value.suggested_action
    assert _snapshot(root, module) == before


@pytest.mark.parametrize("annotated", [False, True])
@pytest.mark.parametrize("note_exists", [False, True])
def test_registry_flag_refreshes_the_current_pin_without_writing(
    bump_copy: tuple[Path, ModuleType], monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str], annotated: bool, note_exists: bool, triage_records: dict,
) -> None:
    """Refresh uses the pinned release, never looks up npm latest, and preserves all bytes."""
    root, module = bump_copy
    note = root / module.CHANGE_NOTE
    if note_exists:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_bytes(b"- Creator words.\r\n\r\n")
    else:
        note.unlink(missing_ok=True)
    source = root / CATALOG
    data = json.loads(source.read_text(encoding="utf-8"))
    data["registry"]["commit"] = COMMIT
    data["registry"]["url"] = (
        f"https://raw.githubusercontent.com/heygen-com/hyperframes/{COMMIT}/registry"
    )
    source.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    notice = root / "NOTICE"
    notice.write_bytes(re.sub(rb"(?m)(^at commit )[0-9a-f]{40}\b",
                             lambda match: match[1] + COMMIT.encode(), notice.read_bytes()))
    current = module.pinned_version(root)
    target = root / TRIAGE
    target.write_text(triage.dumps(triage.document(
        triage_records, commit=COMMIT, version=current,
    )), encoding="utf-8")
    triage_bytes = target.read_bytes()
    triage_mtime = target.stat().st_mtime_ns
    before = _snapshot(root, module)
    before_bytes = source.read_bytes()

    def run_git(args: list[str], cwd: Path) -> str:
        assert args == ["ls-remote", "https://github.com/heygen-com/hyperframes",
                        f"refs/tags/v{current}", f"refs/tags/v{current}^{{}}"]
        assert cwd == root
        return (f"{'a' * 40}\trefs/tags/v{current}\n" if annotated else "") + (
            f"{COMMIT}\trefs/tags/v{current}" + ("^{}" if annotated else "") + "\n"
        )

    monkeypatch.setattr(module, "run_git", run_git)
    calls = _stub_npm(module, monkeypatch, current)
    monkeypatch.setattr(sys, "argv", ["bump_hyperframes.py", "--registry"])
    assert module.main() == 0
    result = json.loads(capsys.readouterr().out)
    assert result["registry"] == {
        "commit": COMMIT, "changed": [], "unchanged": list(data["items"]),
    }
    assert result["triage"] == {"items": 4, "usable": 3,
                                "pending": ["added-helper", "changed-helper", "sample-helper"]}
    assert result["changed"] is False
    assert calls == [["ci", "--ignore-scripts", "--no-audit", "--no-fund"]]
    assert _snapshot(root, module) == before
    assert source.read_bytes() == before_bytes
    assert target.read_bytes() == triage_bytes
    assert target.stat().st_mtime_ns == triage_mtime


def test_registry_refresh_preserves_helper_metadata(bump_copy, monkeypatch):
    root, module = bump_copy
    source = root / CATALOG
    data = json.loads(source.read_text())
    main = "compositions/components/sample-helper.html"
    helper = {"type": "component", "status": "helper", "main": main,
              "upstream_path": "registry/components/sample-helper/sample-helper.html",
              "files": {main: _digest("old synthetic helper")}}
    data["items"]["sample-helper"] = helper
    source.write_text(json.dumps(data, indent=2) + "\n")
    new = _next(module.pinned_version(root))
    _stub_npm(module, monkeypatch, new)
    result = module.bump(root, new)
    assert "sample-helper" in result["registry"]["changed"]
    assert json.loads(source.read_text())["items"]["sample-helper"] == {
        **helper, "files": {main: _digest(_content("sample-helper"))}}




@pytest.mark.parametrize(("note", "expected"), [
    (None, "- Pin the renderer to HyperFrames 1.0.1.\n"),
    ("", "- Pin the renderer to HyperFrames 1.0.1.\n"),
    ("- Pin the renderer to HyperFrames 1.0.0 (creator words).\n",
     "- Pin the renderer to HyperFrames 1.0.1 (creator words).\n"),
    ("- Pin the renderer to HyperFrames 1.0.0 (registry).",
     "- Pin the renderer to HyperFrames 1.0.1 (registry).\n"),
    ("- Something else.\n", "- Pin the renderer to HyperFrames 1.0.1.\n- Something else.\n"),
    ("- Other.\n- Pin the renderer to HyperFrames 1.0.0 (words).\n\n\n",
     "- Other.\n- Pin the renderer to HyperFrames 1.0.1 (words).\n"),
    ("- Pin the renderer to HyperFrames 1.0.0 (one).\n"
     "- Pin the renderer to HyperFrames 1.0.0 (two).",
     "- Pin the renderer to HyperFrames 1.0.1.\n"
     "- Pin the renderer to HyperFrames 1.0.0 (one).\n"
     "- Pin the renderer to HyperFrames 1.0.0 (two).\n"),
])
def test_pin_note_moves_the_pin_and_keeps_creator_words(
    monkeypatch: pytest.MonkeyPatch, note: str | None, expected: str,
) -> None:
    """The change note names the new pin and keeps words a person added."""
    module = _load(ROOT, monkeypatch)
    assert module._pin_note(note, "1.0.0", "1.0.1") == expected


def test_pin_note_lives_in_changes_not_the_changelog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Unreleased has no pin line for a bump to edit, and the pin note names the current pin."""
    module = _load(ROOT, monkeypatch)
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    unreleased = text.split("## Unreleased\n", 1)[-1].split("\n## ", 1)[0]
    assert "Pin the renderer to HyperFrames" not in unreleased
    note = ROOT / module.CHANGE_NOTE
    if note.exists():
        pin = f"- Pin the renderer to HyperFrames {module.pinned_version(ROOT)}"
        assert pin in note.read_text(encoding="utf-8")


WORKFLOW = ROOT / ".github/workflows/hyperframes-bump.yml"
REPO = "cathrynlavery/yap-studio"
BOT = "41898282+github-actions[bot]@users.noreply.github.com"
LATEST = "0.8.209"
# Stands in for gh and git: logs each call and answers from replies.json, applying --jq with jq.
FAKE_CLI = """
import json, re, subprocess, sys
from pathlib import Path
folder = Path(__file__).resolve().parent
args = [Path(__file__).name, *sys.argv[1:]]
with open(folder / "calls.jsonl", "a", encoding="utf-8") as log:
    log.write(json.dumps(args) + "\\n")
replies = json.loads((folder / "replies.json").read_text(encoding="utf-8"))
reply = next((reply for pattern, reply in replies if re.search(pattern, " ".join(args))), {})
out = reply.get("out", "")
if "json" in reply:
    out = json.dumps(reply["json"])
    if "--jq" in args:
        out = subprocess.run(["jq", "-r", args[args.index("--jq") + 1]], input=out,
                             capture_output=True, text=True, check=True).stdout
sys.stdout.write(out)
sys.exit(reply.get("code", 0))
"""
LEGACY = [
    {"number": 47, "headRefName": "hyperframes-bump/0.8.204", "sha": "4" * 40,
     "mergeable": "CONFLICTING"},
    {"number": 55, "headRefName": "hyperframes-bump/0.8.208", "sha": "5" * 40},
]


def _step(name: str) -> str:
    """Return one workflow step's run script without its YAML indent."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = lines.index(f"      - name: {name}")
    run = next(index for index in range(start, len(lines)) if lines[index] == "        run: |")
    script = []
    for line in lines[run + 1:]:
        if line.strip() and not line.startswith(" " * 10):
            break
        script.append(line[10:])
    return "\n".join(script) + "\n"


def test_bump_pr_body_lists_pending_triage_renders() -> None:
    script = _step("Bump the pin and write the PR body")
    assert 'bump["triage"]' in script
    assert '", ".join(bump["triage"]["pending"]) or "none"' in script
    assert "- [ ] On a Mac, run `uv run python scripts/triage_registry.py`" in script
    assert "and commit `triage.json`: {pending}." in script
    assert ("The registry triage in `triage.json` moves to the release commit; "
            "items that are new or changed wait for a test render.") in script


def _open_pr(number: int, ref: str, sha: str, *, owner: str = "cathrynlavery",
             mergeable: str = "MERGEABLE") -> dict:
    """Describe an open PR the way gh pr list --json reports it."""
    return {"number": number, "headRefName": ref, "headRefOid": sha,
            "mergeable": mergeable, "isCrossRepository": owner != "cathrynlavery",
            "headRepository": {"name": "yap-studio"}, "headRepositoryOwner": {"login": owner}}


def _pin_reply(sha: str, version: str) -> tuple[str, dict]:
    """Answer the contents API read of hyperframes.py at one head commit."""
    content = base64.b64encode(f'HYPERFRAMES_VERSION = "{version}"\n'.encode()).decode()
    return rf"^gh api .* ref={sha}", {"json": {"content": content}}


def _run_step(
    tmp_path: Path, name: str, replies: list[tuple[str, dict]], *,
    fakes: tuple[str, ...] = ("gh", "git"), **env: str,
) -> tuple[subprocess.CompletedProcess[str], list[list[str]], dict[str, str]]:
    """Run a workflow step under bash -e with the fake tools answered from replies."""
    if shutil.which("jq") is None:
        pytest.skip("jq is not installed")
    tools = tmp_path / "bin"
    tools.mkdir()
    for tool in fakes:
        (tools / tool).write_text(f"#!{sys.executable}\n{FAKE_CLI}", encoding="utf-8")
        (tools / tool).chmod(0o755)
    (tools / "replies.json").write_text(json.dumps(replies), encoding="utf-8")
    output = tmp_path / "output.txt"
    output.touch()
    result = subprocess.run(
        ["bash", "-e", "-c", _step(name)], cwd=tmp_path, capture_output=True, text=True,
        timeout=60, env={"PATH": f"{tools}{os.pathsep}{os.environ['PATH']}",
                         "GITHUB_OUTPUT": str(output), "GITHUB_REPOSITORY": REPO,
                         "LATEST": LATEST, **env},
    )
    log = tools / "calls.jsonl"
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] \
        if log.exists() else []
    outputs = dict(line.split("=", 1) for line in output.read_text(encoding="utf-8").splitlines())
    return result, calls, outputs


STANDING = "6" * 40


@pytest.mark.parametrize(("scenario", "skip", "pr"), [
    ("new release", "false", ""),
    ("standing PR is current", "true", "60"),
    ("standing PR conflicts", "false", "60"),
    ("standing PR text is stale", "false", "60"),
    ("fork pins it", "true", ""),
    ("person pushed to it", "true", "60"),
    ("person closed it", "true", None),
])
def test_bump_reuses_one_standing_pr_unless_a_person_holds_it(
    tmp_path: Path, scenario: str, skip: str, pr: str | None,
) -> None:
    """One branch is rebuilt for each release; people's commits and closes are respected."""
    open_prs = [_open_pr(item["number"], item["headRefName"], item["sha"],
                         mergeable=item.get("mergeable", "MERGEABLE")) for item in LEGACY]
    open_prs.append(_open_pr(12, "feature/captions", "c" * 40))
    if pr == "60":
        open_prs.append(_open_pr(60, "hyperframes-bump/latest", STANDING, mergeable=(
            "CONFLICTING" if scenario == "standing PR conflicts" else "MERGEABLE")))
    if scenario == "fork pins it":
        open_prs.append(_open_pr(61, "hyperframes-bump/latest", "f" * 40, owner="someone",
                                 mergeable="CONFLICTING"))
    if scenario == "standing PR text is stale":
        # An older bump PR that also pins the release must not stop the standing PR's repair.
        open_prs.insert(0, _open_pr(57, f"hyperframes-bump/{LATEST}", "7" * 40))
    closed = [{"number": 58, "title": "render: pin HyperFrames 0.8.206", "mergedAt": None,
               "isCrossRepository": False}]
    if scenario == "person closed it":
        closed.append({"number": 59, "title": f"render: pin HyperFrames {LATEST}",
                       "mergedAt": None, "isCrossRepository": False})
    authors = [BOT, *(["person@example.com"] if scenario == "person pushed to it" else [])]
    title = "render: pin HyperFrames " + (
        "0.8.208" if scenario == "standing PR text is stale" else LATEST)
    branch = f"{STANDING}\trefs/heads/hyperframes-bump/latest\n" if pr == "60" else ""
    replies = [
        (r"^gh pr list --state closed", {"json": closed}),
        (r"^gh pr list --state open --head hyperframes-bump/latest", {"json": [
            {"number": item["number"], "isCrossRepository": item["isCrossRepository"]}
            for item in open_prs if item["headRefName"] == "hyperframes-bump/latest"]}),
        (r"^gh pr list --state open --limit", {"json": open_prs}),
        (r"^gh pr view 60 --json commits", {"json": {"commits": [
            {"authors": [{"email": email}]} for email in authors]}}),
        (r"^gh pr view 60 --json title", {"json": {"title": title}}),
        (r"^git ls-remote origin refs/heads/hyperframes-bump/latest$", {"out": branch}),
        _pin_reply("4" * 40, "0.8.204"), _pin_reply("5" * 40, "0.8.208"),
        _pin_reply("c" * 40, "0.8.203"), _pin_reply(STANDING, LATEST),
        _pin_reply("f" * 40, LATEST), _pin_reply("7" * 40, LATEST),
    ]
    result, _, outputs = _run_step(tmp_path, "Skip a release that already has a PR", replies)
    assert result.returncode == 0, result.stderr
    assert outputs["branch"] == "hyperframes-bump/latest"
    assert outputs.get("pr") == pr
    assert outputs["skip"] == skip
    if skip == "false":
        assert outputs["head"] == (STANDING if pr else "")
    assert outputs.get("current") == ("true" if scenario == "standing PR is current" else None)
    assert ("::warning::" in result.stdout) is (scenario == "person pushed to it")


@pytest.mark.parametrize("hold", ["false", "true"])
@pytest.mark.parametrize("pr", ["", "60"])
def test_bump_pushes_the_standing_branch_over_the_head_it_checked(
    tmp_path: Path, pr: str, hold: str,
) -> None:
    """The branch moves only from the checked head; the PR is ready with render checks unless held."""
    expected = STANDING if pr else ""
    replies = [(r"^gh pr create", {"out": f"https://github.com/{REPO}/pull/60\n"})]
    result, calls, outputs = _run_step(
        tmp_path, "Open the PR", replies, PR=pr, BRANCH="hyperframes-bump/latest",
        EXPECTED=expected, HAS_BUMP_TOKEN="true" if pr else "false", HOLD=hold,
    )
    assert result.returncode == 0, result.stderr
    title = f"render: pin HyperFrames {LATEST}"
    push = ["git", "push", f"--force-with-lease=refs/heads/hyperframes-bump/latest:{expected}",
            "origin", "HEAD:refs/heads/hyperframes-bump/latest"]
    assert push in calls
    assert outputs["pr"] == "60"
    if pr:
        assert calls.index(["gh", "pr", "ready", "60", "--undo"]) < calls.index(push)
        assert ["gh", "pr", "edit", "60", "--title", title, "--body-file", "pr-body.md"] in calls
        assert not any(call[:3] == ["gh", "pr", "create"] for call in calls)
    else:
        assert ["gh", "pr", "create", "--draft", "--base", "main", "--head",
                "hyperframes-bump/latest", "--title", title, "--body-file", "pr-body.md"] in calls
    dispatch = ["gh", "workflow", "run", "ci.yml", "--ref", "hyperframes-bump/latest"]
    assert (dispatch in calls) is (not pr)
    ready = ["gh", "pr", "ready", "60"]
    renders = ["gh", "workflow", "run", "release-checks.yml", "--ref", "hyperframes-bump/latest",
               "-f", "render=full"]
    assert (ready in calls) is (hold == "false")
    assert (renders in calls) is (hold == "false")
    if hold == "false":
        assert calls.index(push) < calls.index(ready) < calls.index(renders)


def test_bump_stops_when_the_branch_moved_after_the_check(tmp_path: Path) -> None:
    """A push since the check fails the lease, so nothing is overwritten or edited."""
    replies = [(r"^git push", {"code": 1})]
    result, calls, _ = _run_step(
        tmp_path, "Open the PR", replies, PR="60", BRANCH="hyperframes-bump/latest",
        EXPECTED=STANDING, HAS_BUMP_TOKEN="false",
    )
    assert result.returncode != 0
    assert "::warning::" in result.stdout
    assert not any(call[:3] in (["gh", "pr", "edit"], ["gh", "pr", "create"]) for call in calls)
    assert not any(call[:2] == ["gh", "workflow"] for call in calls)


def test_bump_closes_older_bump_prs_as_superseded(tmp_path: Path) -> None:
    """Every other open bump PR from this repo closes; forks and other PRs stay open."""
    open_prs = [*(_open_pr(item["number"], item["headRefName"], item["sha"]) for item in LEGACY),
                _open_pr(12, "feature/captions", "c" * 40),
                _open_pr(60, "hyperframes-bump/latest", STANDING),
                _open_pr(61, "hyperframes-bump/latest", "f" * 40, owner="someone")]
    result, calls, _ = _run_step(
        tmp_path, "Close older bump PRs", [(r"^gh pr list --state open", {"json": open_prs})],
        PR="60",
    )
    assert result.returncode == 0, result.stderr
    assert [call for call in calls if call[:3] == ["gh", "pr", "close"]] == [
        ["gh", "pr", "close", str(number), "--comment",
         f"Superseded by #60, which pins HyperFrames {LATEST}."] for number in (47, 55)
    ]


def test_close_step_runs_after_a_push_or_for_a_current_standing_pr() -> None:
    """A run that finds the standing PR current still finishes closing older bump PRs."""
    lines = WORKFLOW.read_text(encoding="utf-8").splitlines()
    start = lines.index("      - name: Close older bump PRs")
    assert lines[start + 1] == (
        "        if: steps.push.outcome == 'success' || steps.existing.outputs.current == 'true'"
    )
    assert "          PR: ${{ steps.push.outputs.pr || steps.existing.outputs.pr }}" in lines
    assert "        id: push" in lines[lines.index("      - name: Open the PR"):start]


BUMP_REPORT = {"lock_changes": ["hyperframes 0.8.200 -> 0.8.209"],
               "registry": {"changed": ["blocks/title"]}, "triage": {"pending": ["blocks/title"]}}
CHECKLIST = [
    "## Checks before merging",
    "- [ ] Read the notes below for anything that changes renders, captions, fonts, "
    "`hf-seek` or `hyperframes beats`.",
    "- [ ] The `render` CI job passes and layers match the previous pin.",
    "- [ ] Run the registry render tests and look at registry items whose files changed: "
    "blocks/title.",
    "- [ ] On a Mac, run `uv run python scripts/triage_registry.py` to test-render the registry "
    "items the triage marked pending, and commit `triage.json`: blocks/title.",
    "- [ ] If beat detection changed, compare beat grids on real music, as in #193.",
    "- [ ] Add what changed for creators to the pin note in `changes/hyperframes.dependencies.md`.",
]
LEFT = "## What is left\n\nThe checks above.\n"
SHORTENED = ("**Some release notes were shortened to fit the PR body limit. "
             "Follow each link for the full notes.**")


def _release_link(version: str) -> str:
    return f"https://github.com/heygen-com/hyperframes/releases/tag/v{version}"


def _write_body(tmp_path: Path, notes: dict[str, str]) -> str:
    """Run the PR body step for releases after 0.8.200 with the given upstream notes."""
    versions = ["0.8.200", *notes, "0.9.0-beta.1"]
    replies = [(r"^uv run python scripts/bump_hyperframes.py", {"json": BUMP_REPORT}),
               (r"^npm view hyperframes versions", {"json": versions}),
               *((rf"^gh release view v{re.escape(version)} ", {"json": {"body": body}})
                 for version, body in notes.items())]
    result, calls, _ = _run_step(
        tmp_path, "Bump the pin and write the PR body", replies,
        fakes=("gh", "git", "uv", "npm"), CURRENT="0.8.200", LATEST=list(notes)[-1],
    )
    assert result.returncode == 0, result.stderr
    assert [call[3] for call in calls if call[:3] == ["gh", "release", "view"]] == [
        f"v{version}" for version in notes]
    body = (tmp_path / "pr-body.md").read_text(encoding="utf-8")
    for line in CHECKLIST:
        assert line in body
    assert body.endswith(LEFT)
    assert len(body) <= 60001
    return body


@pytest.mark.parametrize(("report", "notes", "hold"), [
    ({"registry": {"changed": []}, "triage": {"pending": []}}, "Faster seek", "false"),
    ({"registry": {"changed": []}, "triage": {"pending": []}}, "Beats line up", "true"),
    ({"registry": {"changed": ["blocks/title"]}, "triage": {"pending": []}}, "Faster", "true"),
])
def test_bump_holds_a_draft_only_when_a_person_must_check(
    tmp_path: Path, report: dict, notes: str, hold: str,
) -> None:
    """Changed registry items, pending test renders or beat changes keep the PR a draft."""
    replies = [(r"^uv run python scripts/bump_hyperframes.py",
                {"json": {"lock_changes": [], **report}}),
               (r"^npm view hyperframes versions", {"json": ["0.8.200", "0.8.201"]}),
               (r"^gh release view v0\.8\.201 ", {"json": {"body": notes}})]
    result, _, outputs = _run_step(
        tmp_path, "Bump the pin and write the PR body", replies,
        fakes=("gh", "git", "uv", "npm"), CURRENT="0.8.200", LATEST="0.8.201",
    )
    assert result.returncode == 0, result.stderr
    assert outputs["hold"] == hold
    body = (tmp_path / "pr-body.md").read_text(encoding="utf-8")
    assert ("This stays a draft until a person checks it" in body) is (hold == "true")
    assert ("It is ready for review" in body) is (hold == "false")


def test_bump_pr_body_quotes_every_release_in_full_when_it_fits(tmp_path: Path) -> None:
    notes = {"0.8.201": "## Fixes\n- Faster seek", "0.8.209": "Captions keep their `font`."}
    body = _write_body(tmp_path, notes)
    assert SHORTENED not in body
    assert "The upstream notes mention: **captions, fonts, hf-seek**." in body
    for version, text in notes.items():
        assert f"<summary>v{version} (upstream release notes, quoted)</summary>" in body
        assert text in body
    assert body.index("v0.8.201 (upstream") < body.index("v0.8.209 (upstream")


def test_bump_pr_body_shortens_the_oldest_notes_to_a_linked_line(tmp_path: Path) -> None:
    """Long notes shrink oldest first; the checklist and What is left always survive."""
    notes = {f"0.8.{201 + index}": f"## Release {index} `headline`\n" + "x" * 11000
             for index in range(8)}
    body = _write_body(tmp_path, notes)
    assert SHORTENED in body
    assert "[v0.8.201](" + _release_link("0.8.201") + "): `Release 0 'headline'`" in body
    assert "<summary>v0.8.201 (upstream" not in body
    assert "<summary>v0.8.208 (upstream release notes, quoted)</summary>" in body
    shortened = [version for version in notes if f"<summary>v{version} (upstream" not in body]
    assert shortened == list(notes)[:len(shortened)]
    for version in shortened:
        assert f"- [v{version}]({_release_link(version)})" in body
    assert body.index(SHORTENED) > body.index("## Upstream release notes")


def test_bump_pr_body_links_the_releases_page_when_summaries_do_not_fit(
    tmp_path: Path,
) -> None:
    notes = {f"0.8.{201 + index}": "y" * 400 for index in range(300)}
    body = _write_body(tmp_path, notes)
    assert SHORTENED in body
    match = re.search(r"- (\d+) older releases: see https://github.com/heygen-com/hyperframes/"
                      r"releases\n", body)
    assert match is not None
    dropped = int(match[1])
    assert f"[v0.8.{200 + dropped}](" not in body
    assert f"[v0.8.{201 + dropped}](" in body
    assert "[v0.8.500](" + _release_link("0.8.500") + ")" in body

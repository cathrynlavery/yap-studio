"""Render preflight diagnostics use synthetic paths and disk measurements."""

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import conftest
import pytest


def _fake_install(prefix: Path) -> Path:
    """Write an install that passes every check except the pinned GSAP file."""
    from yap_studio.render import hyperframes

    browser = prefix.parent / "browser"
    browser.parent.mkdir(parents=True, exist_ok=True)
    browser.write_text("synthetic browser")
    executable = prefix / "node_modules" / ".bin" / "hyperframes"
    executable.parent.mkdir(parents=True)
    executable.write_text("#!/bin/sh\n")
    executable.chmod(0o755)
    (prefix / "install.json").write_text(json.dumps({
        "version": hyperframes.HYPERFRAMES_VERSION,
        "lock_sha256": hyperframes._lock_sha256(),
        "node_version": "v22.19.0",
        "browser_path": str(browser),
    }))
    return prefix / "node_modules" / "gsap" / "dist" / hyperframes.GSAP_SCRIPT


def test_install_without_pinned_gsap_is_not_intact(tmp_path: Path, monkeypatch) -> None:
    from yap_studio.render import hyperframes

    prefix = tmp_path / "renderer" / f"hyperframes-{hyperframes.HYPERFRAMES_VERSION}"
    gsap = _fake_install(prefix)
    reason = conftest._renderer_install_failure(prefix)
    assert reason is not None and "GSAP" in reason and str(gsap) in reason

    gsap.parent.mkdir(parents=True)
    gsap.write_text("altered")
    assert "GSAP" in (conftest._renderer_install_failure(prefix) or "")

    monkeypatch.setattr(hyperframes, "GSAP_SHA256", hashlib.sha256(b"altered").hexdigest())
    assert conftest._renderer_install_failure(prefix) is None


@pytest.mark.parametrize(("free", "minimum", "fails"), [
    (9.9, 10, True), (10, 10, False), (11, 10, False), (0, 0, False), (2, 3, True),
])
def test_space_failure(tmp_path: Path, free: float, minimum: float, fails: bool) -> None:
    message = conftest._render_space_failure(tmp_path, free, minimum)
    assert (message is not None) == fails
    if message:
        assert str(tmp_path) in message
        assert f"{free:.2f} GB free" in message
        assert f"minimum {minimum:g} GB" in message
        assert "macOS can purge caches when the disk is nearly full" in message


def test_lost_install_message(tmp_path: Path) -> None:
    assert conftest._render_loss_message(tmp_path, None, 20) is None
    message = conftest._render_loss_message(tmp_path, "metadata missing", 1.25)
    for text in (str(tmp_path), "vanished during this run", "metadata missing", "1.25 GB",
                 "Render failures in this run come from that", "renderer install",
                 "rerun instead of debugging the tests"):
        assert text in message


def test_free_space_uses_nearest_existing_parent(tmp_path: Path, monkeypatch) -> None:
    measured = []

    def usage(root):
        measured.append(root)
        return SimpleNamespace(free=12_500_000_000)

    monkeypatch.setattr(conftest.shutil, "disk_usage", usage)
    root = tmp_path / "missing/tools"
    assert conftest._tools_free_gb(root) == 12.5
    assert measured == [tmp_path]
    assert not root.exists()


def test_real_tools_root_matches_the_shared_renderer_fixture(tmp_path: Path, monkeypatch) -> None:
    from yap_studio.cache import tools_root

    monkeypatch.setenv("YAP_STUDIO_CACHE", str(tmp_path / "override"))
    assert conftest._real_tools_root() == tools_root().resolve() == tmp_path / "override"
    assert not (tmp_path / "override").exists()


@pytest.fixture
def preflight(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("YAP_STUDIO_RENDER_TESTS", "1")
    monkeypatch.delenv("YAP_STUDIO_TEST_MIN_FREE_GB", raising=False)
    monkeypatch.setattr(conftest, "_real_tools_root", lambda: tmp_path)
    monkeypatch.setattr(conftest, "_tools_free_gb", lambda root: 20)
    monkeypatch.setattr(conftest, "_renderer_install_failure", lambda prefix: None)
    return SimpleNamespace(config=SimpleNamespace(stash=pytest.Stash()))


@pytest.mark.parametrize("worker", [False, True])
def test_preflight_only_runs_on_opted_in_controller(preflight, monkeypatch, worker) -> None:
    if worker:
        preflight.config.workerinput = {}
    else:
        monkeypatch.delenv("YAP_STUDIO_RENDER_TESTS")
    monkeypatch.setattr(conftest, "_real_tools_root", lambda: pytest.fail("preflight ran"))
    conftest.pytest_sessionstart(preflight)
    assert conftest._RENDER_START not in preflight.config.stash


@pytest.mark.parametrize(("free", "reason", "match"), [
    (9, None, "minimum 10 GB"), (20, "metadata missing", "renderer install first"),
])
def test_preflight_stops_before_suite(preflight, monkeypatch, free, reason, match) -> None:
    monkeypatch.setattr(conftest, "_tools_free_gb", lambda root: free)
    monkeypatch.setattr(conftest, "_renderer_install_failure", lambda prefix: reason)
    with pytest.raises(pytest.exit.Exception, match=match) as exc:
        conftest.pytest_sessionstart(preflight)
    assert exc.value.returncode == pytest.ExitCode.USAGE_ERROR
    assert conftest._RENDER_START not in preflight.config.stash


@pytest.mark.parametrize("minimum", ["0", "5"])
def test_preflight_space_override_and_loss_summary(preflight, monkeypatch, minimum) -> None:
    monkeypatch.setenv("YAP_STUDIO_TEST_MIN_FREE_GB", minimum)
    monkeypatch.setattr(conftest, "_tools_free_gb", lambda root: 5)
    conftest.pytest_sessionstart(preflight)
    assert conftest._RENDER_START in preflight.config.stash
    lines = []
    reporter = SimpleNamespace(config=preflight.config,
                               write_sep=lambda *args: lines.append(" ".join(args)),
                               write_line=lines.append)
    monkeypatch.setattr(conftest, "_OWNER_FOLDER_CHANGES", [])
    conftest.pytest_terminal_summary(reporter)
    assert lines == []
    monkeypatch.setattr(conftest, "_renderer_install_failure", lambda prefix: "files missing")
    conftest.pytest_terminal_summary(reporter)
    assert "RENDERER INSTALL VANISHED" in lines[0]
    assert "files missing" in lines[1] and "5.00 GB" in lines[1]


@pytest.mark.parametrize("minimum", ["invalid", "-1", "nan", "inf"])
def test_preflight_rejects_invalid_minimum(preflight, monkeypatch, minimum) -> None:
    monkeypatch.setenv("YAP_STUDIO_TEST_MIN_FREE_GB", minimum)
    with pytest.raises(pytest.exit.Exception, match="finite nonnegative"):
        conftest.pytest_sessionstart(preflight)

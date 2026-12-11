"""Tests for alpha.splice and partial-span rendering in hyperframes.render_layer."""

from __future__ import annotations

import math
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from yap_studio import ffmpeg
from yap_studio.errors import InputError, OutputPathError, ProcessingError, ValidationError
from yap_studio.render import alpha, hyperframes, layer_checks
from yap_studio.render.hyperframes import (
    GSAP_SCRIPT,
    HYPERFRAMES_VERSION,
    RendererInstall,
    layer_duration_s,
    render_layer,
)

pytestmark = pytest.mark.usefixtures("_no_real_node")


def _make_prores_layer(
    directory: Path,
    name: str,
    *,
    frames: int,
    fps: int = 30,
    source: str = "testsrc2",
    size: str = "160x90",
) -> Path:
    """Build a synthetic BT.709 ProRes 4444 alpha clip through convert_to_bt709."""
    raw = directory / f".raw-{name}"
    out = directory / name
    duration = (frames + 2) / fps
    ffmpeg.run(
        [
            "ffmpeg",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"{source}=size={size}:rate={fps}:duration={duration:.4f}",
            "-frames:v",
            str(frames),
            "-vf",
            "format=yuva444p10le",
            "-c:v",
            "prores_ks",
            "-profile:v",
            "4444",
            "-pix_fmt",
            "yuva444p10le",
            "-vendor",
            "apl0",
            str(raw),
        ],
        timeout_s=60,
    )
    alpha.convert_to_bt709(raw, out, frames=frames)
    raw.unlink()
    return out


def _packet_hashes(path: Path) -> list[str]:
    result = ffmpeg.run(
        ["ffmpeg", "-i", str(path), "-map", "0:v:0", "-c", "copy", "-f", "framemd5", "-"],
        timeout_s=60,
    )
    return [
        line.split(",")[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


def _decoded_hashes(path: Path) -> list[str]:
    result = ffmpeg.run(
        [
            "ffmpeg",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-pix_fmt",
            "rgba",
            "-f",
            "framemd5",
            "-",
        ],
        timeout_s=60,
    )
    return [
        line.split(",")[-1].strip()
        for line in result.stdout.splitlines()
        if line and not line.startswith("#")
    ]


def _packet_timing(path: Path) -> list[tuple[int, int, int]]:
    result = ffmpeg.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts,dts,duration",
            "-of",
            "csv=p=0",
            str(path),
        ],
        timeout_s=60,
    )
    rows = []
    for line in result.stdout.splitlines():
        pts, dts, dur = line.split(",")
        rows.append((int(pts), int(dts), int(dur)))
    return rows


def _composition(
    root: Path,
    *,
    frames: int = 90,
    width: int = 160,
    height: int = 90,
    fps: int = 30,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    duration = layer_duration_s(frames, fps)
    (root / "index.html").write_text(
        "<!doctype html><html data-composition-variables='[]'><head><style>"
        "html,body{margin:0;background:transparent}"
        "</style></head><body>"
        f'<div data-composition-id="test" data-no-timeline data-duration="{duration}" '
        f'data-width="{width}" data-height="{height}" '
        f'style="width:{width}px;height:{height}px">'
        '<div style="width:100%;height:100%;background: rgba(200, 60, 40, 0.50196)"></div>'
        "</div></body></html>",
        encoding="utf-8",
    )
    return root


def _stub_install(root: Path) -> RendererInstall:
    root.mkdir(parents=True, exist_ok=True)
    executable = root / "fake-hyperframes"
    executable.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    executable.chmod(0o755)
    return RendererInstall(HYPERFRAMES_VERSION, root, executable, None, "v22.0.0")


@pytest.mark.parametrize(
    ("frames", "fps", "start", "end"),
    [
        (90, 30, 30, 60),
        (90, 30, 0, 30),
        (90, 30, 60, 90),
        (90, 30, 0, 90),
        (95, 30, 60, 95),
        (72, 24, 24, 48),
    ],
)
def test_splice_preserves_packets_timing_and_tags(
    tmp_path: Path, frames: int, fps: int, start: int, end: int
) -> None:
    base = _make_prores_layer(tmp_path, "base.mov", frames=frames, fps=fps, source="testsrc2")
    middle = _make_prores_layer(
        tmp_path, "middle.mov", frames=end - start, fps=fps, source="smptebars"
    )
    out = tmp_path / "spliced.mov"
    work = tmp_path / "work"
    work.mkdir()

    returned = alpha.splice(base, middle, out, start=start, end=end, frames=frames, work_dir=work)
    assert returned == out and out.is_file()

    base_hashes = _packet_hashes(base)
    middle_hashes = _packet_hashes(middle)
    spliced_hashes = _packet_hashes(out)
    assert len(spliced_hashes) == frames
    assert spliced_hashes[:start] == base_hashes[:start]
    assert spliced_hashes[start:end] == middle_hashes
    assert spliced_hashes[end:] == base_hashes[end:]

    assert _packet_timing(out) == _packet_timing(base)

    info = ffmpeg.probe(out)
    assert info.video_frames == frames
    assert info.fps == fps and not info.variable_frame_rate
    assert info.video_duration_s == pytest.approx(frames / fps, abs=1e-4)
    assert (info.color_space, info.color_transfer, info.color_primaries) == (
        "bt709",
        "bt709",
        "bt709",
    )
    assert info.pix_fmt is not None and info.pix_fmt.startswith("yuva444p1")
    assert list(work.iterdir()) == []
    assert not list(tmp_path.glob(".yap_tmp_*"))


@pytest.mark.parametrize("which", ["base", "middle"])
def test_splice_rejects_frame_mismatch_before_ffmpeg_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    base = _make_prores_layer(
        tmp_path, "base.mov", frames=60 if which == "base" else 90, source="testsrc2"
    )
    middle = _make_prores_layer(
        tmp_path, "middle.mov", frames=29 if which == "middle" else 30, source="smptebars"
    )
    original = ffmpeg.run

    def only_probe(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[object]:
        if cmd[0] == "ffmpeg":
            pytest.fail("frame mismatch reached ffmpeg copy")
        return original(cmd, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ffmpeg, "run", only_probe)
    out = tmp_path / "mismatch.mov"
    with pytest.raises(ProcessingError) as caught:
        alpha.splice(base, middle, out, start=30, end=60, frames=90)
    assert caught.value.code == "layer_frame_mismatch"
    assert caught.value.suggested_action
    assert not out.exists()


@pytest.mark.parametrize(("start", "end"), [(15, 60), (0, 45), (29, 61)])
def test_splice_rejects_subsecond_span_before_ffmpeg_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, start: int, end: int
) -> None:
    base = _make_prores_layer(tmp_path, "base.mov", frames=95, source="testsrc2")
    middle = _make_prores_layer(tmp_path, "middle.mov", frames=end - start, source="smptebars")
    original = ffmpeg.run

    def only_probe(cmd: list[str], **kwargs: object) -> subprocess.CompletedProcess[object]:
        if cmd[0] == "ffmpeg":
            pytest.fail("sub-second span reached ffmpeg copy")
        return original(cmd, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(ffmpeg, "run", only_probe)
    out = tmp_path / "subsecond.mov"
    with pytest.raises(ValidationError):
        alpha.splice(base, middle, out, start=start, end=end, frames=95)
    assert not out.exists()


@pytest.mark.parametrize("fault", ["frames", "tags", "alpha"])
def test_splice_rejects_bad_output_before_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: str
) -> None:
    base = _make_prores_layer(tmp_path, "base.mov", frames=60, source="testsrc2")
    middle = _make_prores_layer(tmp_path, "middle.mov", frames=30, source="smptebars")
    original = ffmpeg.probe

    def probe(path: Path) -> ffmpeg.MediaInfo:
        info = original(path)
        if path not in {base, middle}:
            if fault == "frames":
                return replace(info, video_frames=59)
            if fault == "tags":
                return replace(info, color_primaries=None)
            return replace(info, pix_fmt="yuv444p10le")
        return info

    monkeypatch.setattr(ffmpeg, "probe", probe)
    out = tmp_path / "bad.mov"
    with pytest.raises(ProcessingError) as caught:
        alpha.splice(base, middle, out, start=0, end=30, frames=60)
    assert caught.value.code == (
        "layer_frame_mismatch" if fault == "frames" else "layer_colour_tags"
    )
    assert not out.exists()
    assert not list(tmp_path.glob(".yap_tmp_*"))
    assert not list(tmp_path.glob(".layer-splice-*"))


def test_splice_refuses_to_overwrite_base(tmp_path: Path) -> None:
    base = _make_prores_layer(tmp_path, "base.mov", frames=60, source="testsrc2")
    middle = _make_prores_layer(tmp_path, "middle.mov", frames=30, source="smptebars")
    before = base.read_bytes()
    with pytest.raises(OutputPathError):
        alpha.splice(base, middle, base, start=0, end=30, frames=60)
    assert base.read_bytes() == before


def test_render_layer_passes_start_end_for_span_and_omits_without(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    frames = 95
    fps = 30
    comp = _composition(tmp_path / "comp", frames=frames, fps=fps)
    install = _stub_install(tmp_path / "bin")
    base = _make_prores_layer(tmp_path, "base.mov", frames=frames, fps=fps, source="testsrc2")

    calls: list[list[str]] = []
    check_calls: list[dict[str, object]] = []
    seen_work_dirs: list[Path | None] = []
    real_splice = alpha.splice

    def fake_check_layer(
        composition_dir: Path, variables: object, **kwargs: object
    ) -> dict[str, object]:
        check_calls.append({"dir": composition_dir, **kwargs})
        return {"ok": True}

    def fake_run_renderer(executable: Path, args: list[str], *, timeout_s: float) -> str:
        calls.append(list(args))
        out_path = Path(args[args.index("-o") + 1])
        start_s = float(args[args.index("--start") + 1]) if "--start" in args else 0.0
        end_s = float(args[args.index("--end") + 1]) if "--end" in args else None
        span_frames = (
            round(end_s * fps) - round(start_s * fps)
            if end_s is not None
            else frames - round(start_s * fps)
        )
        produced = _make_prores_layer(
            out_path.parent,
            out_path.name + ".gen.mov",
            frames=span_frames,
            fps=fps,
            source="smptebars",
        )
        produced.replace(out_path)
        return ""

    def spy_splice(*args: object, **kwargs: object) -> Path:
        seen_work_dirs.append(kwargs.get("work_dir"))  # type: ignore[arg-type]
        return real_splice(*args, **kwargs)  # type: ignore[arg-type,misc]

    monkeypatch.setattr(layer_checks, "check_layer", fake_check_layer)
    monkeypatch.setattr(hyperframes, "_run_renderer", fake_run_renderer)
    monkeypatch.setattr(alpha, "splice", spy_splice)

    # Full render without span: no --start / --end and args match full render exactly.
    full_out = tmp_path / "full.mov"
    full_result = render_layer(
        comp, full_out, frames=frames, variables={}, fps=fps, install=install
    )
    assert "--start" not in calls[-1] and "--end" not in calls[-1]
    assert calls[-1][:-2] == [
        "render",
        str(comp.absolute()),
        "--format",
        "mov",
        "--variables-file",
        str((comp / "variables.json").absolute()),
        "--strict-variables",
        "--no-best-effort",
        "--quiet",
        "--fps",
        str(fps),
        "--workers",
        str(hyperframes.RENDER_WORKERS),
        "--experimental-fast-capture=false",
    ]
    assert full_result.frames == frames and full_result.checks == {"ok": True}

    # Middle span: passes both --start and --end, keeps base packets outside [30, 60).
    mid_out = tmp_path / "mid.mov"
    mid_result = render_layer(
        comp, mid_out, frames=frames, variables={}, fps=fps, install=install,
        span=(30, 60), base=base,
    )
    mid_args = calls[-1]
    assert mid_args[mid_args.index("--start") + 1] == "1"
    assert mid_args[mid_args.index("--end") + 1] == "2"
    assert mid_result.frames == frames
    assert mid_result.duration_s == full_result.duration_s
    assert mid_result.checks == {"ok": True}
    assert seen_work_dirs[-1] == comp
    assert _packet_hashes(mid_out)[:30] == _packet_hashes(base)[:30]
    assert _packet_hashes(mid_out)[60:] == _packet_hashes(base)[60:]
    assert _packet_hashes(mid_out)[30:60] != _packet_hashes(base)[30:60]

    # Tail span ending at non-whole-second `frames`: passes --start 2 and fractional --end.
    tail_out = tmp_path / "tail.mov"
    tail_result = render_layer(
        comp, tail_out, frames=frames, variables={}, fps=fps, install=install,
        span=(60, 95), base=base,
    )
    tail_args = calls[-1]
    assert tail_args[tail_args.index("--start") + 1] == "2"
    assert "--end" in tail_args
    assert round(float(tail_args[tail_args.index("--end") + 1]) * fps) == 95
    assert tail_result.frames == frames
    assert _packet_hashes(tail_out)[:60] == _packet_hashes(base)[:60]
    assert _packet_hashes(tail_out)[60:] != _packet_hashes(base)[60:]

    # Leading span starting at 0: passes --start 0 and --end 1.
    head_out = tmp_path / "head.mov"
    render_layer(
        comp, head_out, frames=frames, variables={}, fps=fps, install=install,
        span=(0, 30), base=base,
    )
    head_args = calls[-1]
    assert head_args[head_args.index("--start") + 1] == "0"
    assert head_args[head_args.index("--end") + 1] == "1"
    assert _packet_hashes(head_out)[30:] == _packet_hashes(base)[30:]

    # Checks ran identically for every render, and no intermediate files remain in comp.
    assert len(check_calls) == 4
    assert sorted(p.name for p in comp.iterdir()) == ["index.html"]


def test_render_layer_cleans_intermediates_on_splice_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    comp = _composition(tmp_path / "comp", frames=90, fps=30)
    install = _stub_install(tmp_path / "bin")
    wrong_base = _make_prores_layer(tmp_path, "base.mov", frames=60, fps=30, source="testsrc2")

    def fake_run_renderer(executable: Path, args: list[str], *, timeout_s: float) -> str:
        out_path = Path(args[args.index("-o") + 1])
        produced = _make_prores_layer(
            out_path.parent, out_path.name + ".gen.mov", frames=30, fps=30, source="smptebars"
        )
        produced.replace(out_path)
        return ""

    monkeypatch.setattr(hyperframes, "_run_renderer", fake_run_renderer)
    out = tmp_path / "failed.mov"
    with pytest.raises(ProcessingError) as caught:
        render_layer(
            comp, out, frames=90, variables={}, fps=30, install=install, checks=False,
            span=(30, 60), base=wrong_base,
        )
    assert caught.value.code == "layer_frame_mismatch"
    assert not out.exists()
    assert sorted(p.name for p in comp.iterdir()) == ["index.html"]


@pytest.mark.parametrize(
    ("span", "base_kind", "expected"),
    [
        ((0, 30), "none", ValidationError),
        (None, "valid", ValidationError),
        ((-30, 30), "valid", ValidationError),
        ((30, 30), "valid", ValidationError),
        ((60, 30), "valid", ValidationError),
        ((30, 120), "valid", ValidationError),
        ((15, 60), "valid", ValidationError),
        ((0, 45), "valid", ValidationError),
        ((0, 30, 60), "valid", ValidationError),
        ((False, 30), "valid", ValidationError),
        ((0, 30), "mp4", ValidationError),
        ((0, 30), "missing", InputError),
        ((0, 30), "same_as_out", OutputPathError),
    ],
)
def test_render_layer_rejects_bad_span_or_base(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    span: object,
    base_kind: str,
    expected: type[Exception],
) -> None:
    comp = _composition(tmp_path / "comp", frames=90, fps=30)
    install = _stub_install(tmp_path / "bin")
    valid_base = tmp_path / "base.mov"
    valid_base.write_bytes(b"placeholder")
    out = tmp_path / "out.mov"

    if base_kind == "none":
        base: Path | None = None
    elif base_kind == "valid":
        base = valid_base
    elif base_kind == "mp4":
        base = tmp_path / "base.mp4"
        base.write_bytes(b"placeholder")
    elif base_kind == "missing":
        base = tmp_path / "does-not-exist.mov"
    else:
        base = valid_base
        out = valid_base

    def fail_renderer(*args: object, **kwargs: object) -> str:
        pytest.fail("bad span or base reached _run_renderer")

    monkeypatch.setattr(hyperframes, "_run_renderer", fail_renderer)
    with pytest.raises(expected):
        render_layer(
            comp, out, frames=90, variables={}, fps=30, install=install, checks=False,
            span=span,  # type: ignore[arg-type]
            base=base,
        )


def _gsap_span_composition(
    root: Path,
    *,
    middle_color: str,
    last_color: str = "rgba(120,220,80,1)",
    frames: int = 90,
    fps: int = 30,
) -> Path:
    """Build a 3-second GSAP composition with configurable middle and final bar colours."""
    root.mkdir(parents=True, exist_ok=True)
    duration = layer_duration_s(frames, fps)
    # Isolate each box to its own 1-second window so splicing one second matches a full render.
    html = (
        "<!doctype html><html data-composition-variables='[]'><head><style>"
        "html,body{margin:0;background:transparent}"
        ".bar{position:absolute;left:0;width:40px;height:20px;opacity:0}"
        "#a{top:10px;background:rgba(40,180,220,1)}"
        f"#b{{top:35px;background:{middle_color}}}"
        f"#c{{top:60px;background:{last_color}}}"
        f'</style><script src="{GSAP_SCRIPT}"></script></head><body>'
        f'<div data-composition-id="span-test" data-duration="{duration}" '
        'data-width="160" data-height="90" style="position:relative;width:160px;height:90px">'
        '<div id="a" class="bar"></div>'
        '<div id="b" class="bar"></div>'
        '<div id="c" class="bar"></div>'
        "</div><script>"
        "window.__timelines = window.__timelines || {};"
        'const tl = gsap.timeline({paused: true});'
        'tl.set("#a", {opacity: 1}, 0)'
        '.to("#a", {x: 100, duration: 0.9, ease: "none"}, 0)'
        '.set("#a", {opacity: 0}, 1.0)'
        '.set("#b", {opacity: 1}, 1.0)'
        '.to("#b", {x: 100, duration: 0.9, ease: "none"}, 1.0)'
        '.set("#b", {opacity: 0}, 2.0)'
        '.set("#c", {opacity: 1}, 2.0)'
        '.to("#c", {x: 100, duration: 0.9, ease: "none"}, 2.0);'
        'window.__timelines["span-test"] = tl;'
        "</script></body></html>"
    )
    (root / "index.html").write_text(html, encoding="utf-8")
    return root


@pytest.mark.render
def test_real_gsap_span_splice_matches_changed_full_render(tmp_path: Path) -> None:
    frames = 90
    fps = 30
    comp_v1 = _gsap_span_composition(
        tmp_path / "v1", middle_color="rgba(220,60,40,1)", frames=frames
    )
    comp_v2 = _gsap_span_composition(
        tmp_path / "v2", middle_color="rgba(240,200,30,1)", frames=frames
    )
    full_v1 = tmp_path / "full-v1.mov"
    full_v2 = tmp_path / "full-v2.mov"
    spliced_v2 = tmp_path / "spliced-v2.mov"

    render_layer(
        comp_v1, full_v1, frames=frames, variables={}, fps=fps, checks=False, browser_gpu=False
    )
    render_layer(
        comp_v2, full_v2, frames=frames, variables={}, fps=fps, checks=False, browser_gpu=False
    )
    result = render_layer(
        comp_v2,
        spliced_v2,
        frames=frames,
        variables={},
        fps=fps,
        checks=False,
        browser_gpu=False,
        span=(30, 60),
        base=full_v1,
    )

    assert result.frames == frames
    assert math.isclose(result.duration_s, layer_duration_s(frames, fps))
    assert _decoded_hashes(spliced_v2) == _decoded_hashes(full_v2)
    assert _packet_hashes(spliced_v2)[:30] == _packet_hashes(full_v1)[:30]
    assert _packet_hashes(spliced_v2)[60:] == _packet_hashes(full_v1)[60:]
    assert _packet_hashes(spliced_v2)[30:60] != _packet_hashes(full_v1)[30:60]


@pytest.mark.render
def test_real_gsap_span_to_layer_end_matches_changed_full_render(tmp_path: Path) -> None:
    frames = 90
    fps = 30
    comp_v1 = _gsap_span_composition(
        tmp_path / "v1",
        middle_color="rgba(220,60,40,1)",
        last_color="rgba(120,220,80,1)",
        frames=frames,
    )
    comp_v2 = _gsap_span_composition(
        tmp_path / "v2",
        middle_color="rgba(220,60,40,1)",
        last_color="rgba(200,80,220,1)",
        frames=frames,
    )
    full_v1 = tmp_path / "full-v1.mov"
    full_v2 = tmp_path / "full-v2.mov"
    spliced_v2 = tmp_path / "spliced-v2.mov"

    render_layer(
        comp_v1, full_v1, frames=frames, variables={}, fps=fps, checks=False, browser_gpu=False
    )
    render_layer(
        comp_v2, full_v2, frames=frames, variables={}, fps=fps, checks=False, browser_gpu=False
    )
    result = render_layer(
        comp_v2,
        spliced_v2,
        frames=frames,
        variables={},
        fps=fps,
        checks=False,
        browser_gpu=False,
        span=(60, 90),
        base=full_v1,
    )

    assert result.frames == frames
    assert math.isclose(result.duration_s, layer_duration_s(frames, fps))
    assert _decoded_hashes(spliced_v2) == _decoded_hashes(full_v2)
    assert _packet_hashes(spliced_v2)[:60] == _packet_hashes(full_v1)[:60]
    assert _packet_hashes(spliced_v2)[60:] != _packet_hashes(full_v1)[60:]

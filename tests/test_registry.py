"""Operation registry schema and drift tests."""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import pytest

from yap_studio.brief import brief_approve, brief_set, brief_show
from yap_studio.cli import _parser
from yap_studio.covers.feed_library import discover
from yap_studio.disk import archive, disk, restore
from yap_studio.errors import ValidationError
from yap_studio.feedback.changes import changes_report
from yap_studio.feedback.release import version_mix, version_rollback
from yap_studio.media.usage import media_backfill, media_unused, media_used, media_where
from yap_studio.project.model import Project, Take
from yap_studio.registry import REGISTRY, Op
from yap_studio.verify import verify


def test_verify_params_match_signature() -> None:
    op = REGISTRY["verify"]
    expected = [
        parameter
        for name, parameter in inspect.signature(verify).parameters.items()
        if name not in op.excluded_params
    ]
    actual = op.params()
    assert [param.name for param in actual] == [parameter.name for parameter in expected]
    assert [param.required for param in actual] == [
        parameter.default is inspect.Parameter.empty for parameter in expected
    ]
    assert [param.default for param in actual] == [parameter.default for parameter in expected]


def test_verify_registry_keeps_public_parameters_without_transitions() -> None:
    """Internal transition support must not change the registered operation schema."""
    op = REGISTRY["verify"]
    expected = {
        "media": {"type": "string"},
        "edl": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "source": {"anyOf": [{"type": "array", "items": {"type": "string"}},
                             {"type": "null"}], "default": None},
        "asr": {"type": "string",
                "enum": ["auto", "parakeet-mlx", "parakeet-onnx", "faster-whisper", "none"],
                "default": "auto"},
        "asr_model": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "loudness_target": {"type": "number", "default": -14.0},
        "strict": {"type": "boolean", "default": False},
        "report": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "artifacts": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "detail": {"type": "string", "enum": ["summary", "full"], "default": "summary"},
        "platform": {"type": "string", "enum": ["none", "youtube", "shorts", "tiktok", "reels"],
                     "default": "none"},
        "loudness": {"type": "string", "enum": ["check", "note"], "default": "check"},
        "screen_text": {"type": "boolean", "default": False},
    }
    assert op.fn is verify
    assert list(inspect.signature(verify).parameters) == list(expected)
    schema = op.input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["media"]
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == list(expected)
    assert {
        name: {key: value for key, value in property_schema.items() if key != "description"}
        for name, property_schema in schema["properties"].items()
    } == expected


def test_verify_params_derive_literals_arrays_and_descriptions() -> None:
    params = {param.name: param for param in REGISTRY["verify"].params()}
    assert params["asr"].enum == (
        "auto",
        "parakeet-mlx",
        "parakeet-onnx",
        "faster-whisper",
        "none",
    )
    assert params["source"].json_type == "array"
    assert params["source"].items == "string"
    assert params["source"].nullable is True
    assert params["loudness"].enum == ("check", "note")
    assert params["loudness"].default == "check"
    assert "true peak" in params["loudness"].description
    assert "intermediate render" in params["loudness"].description
    assert all(param.description for param in params.values())


def test_unsupported_parameter_type_fails_loudly() -> None:
    def unsupported(value: dict[str, str]) -> dict:
        """Use an unsupported value.

        Args:
            value: Unsupported mapping.
        """
        return value

    with pytest.raises(TypeError, match="unsupported operation parameter type"):
        Op("unsupported", unsupported, "Unsupported.", "None.").params()


def test_call_rejects_unknown_argument() -> None:
    with pytest.raises(ValidationError, match="unknown parameter"):
        REGISTRY["verify"].call({"media": "video.mp4", "surprise": True})


def test_disk_registry_schema_matches_signature() -> None:
    op = REGISTRY["disk"]
    expected = {
        "projects": {"anyOf": [{"type": "array", "items": {"type": "string"}},
                               {"type": "null"}], "default": None},
        "clean": {"type": "boolean", "default": False},
        "yes": {"type": "boolean", "default": False},
    }
    assert op.fn is disk
    assert list(inspect.signature(disk).parameters) == list(expected)
    schema = op.input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == []
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == list(expected)
    assert {
        name: {key: value for key, value in property_schema.items() if key != "description"}
        for name, property_schema in schema["properties"].items()
    } == expected
    assert all(param.description for param in op.params())


def test_archive_and_restore_registry_schemas_match_signatures() -> None:
    archive_op = REGISTRY["archive"]
    archive_expected = {
        "project": {"type": "string"},
        "to": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "with_final": {"type": "boolean", "default": False},
    }
    assert archive_op.fn is archive
    assert list(inspect.signature(archive).parameters) == list(archive_expected)
    archive_schema = archive_op.input_schema()
    assert archive_schema["type"] == "object"
    assert archive_schema["required"] == ["project"]
    assert archive_schema["additionalProperties"] is False
    assert list(archive_schema["properties"]) == list(archive_expected)
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in archive_schema["properties"].items()
    } == archive_expected
    assert all(param.description for param in archive_op.params())

    restore_op = REGISTRY["restore"]
    restore_expected = {
        "archive": {"type": "string"},
        "directory": {"type": "string"},
    }
    assert restore_op.fn is restore
    assert list(inspect.signature(restore).parameters) == list(restore_expected)
    restore_schema = restore_op.input_schema()
    assert restore_schema["type"] == "object"
    assert restore_schema["required"] == ["archive", "directory"]
    assert restore_schema["additionalProperties"] is False
    assert list(restore_schema["properties"]) == list(restore_expected)
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in restore_schema["properties"].items()
    } == restore_expected
    assert all(param.description for param in restore_op.params())


def test_cli_covers_every_registry_parameter() -> None:
    parser = _parser()
    subparsers = next(
        action
        for action in parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    verify_parser = subparsers.choices["verify"]
    actions = {action.dest: action for action in verify_parser._actions}
    assert actions["loudness"].choices == ("check", "note")
    assert actions["loudness"].default == "check"
    for param in REGISTRY["verify"].params():
        assert param.name in actions
        if param.name == "media":
            assert actions[param.name].option_strings == []
        elif param.name == "screen_text":
            assert "--secrets" in actions[param.name].option_strings
        else:
            assert f"--{param.name.replace('_', '-')}" in actions[param.name].option_strings

    disk_parser = subparsers.choices["disk"]
    disk_actions = {action.dest: action for action in disk_parser._actions}
    for param in REGISTRY["disk"].params():
        assert param.name in disk_actions
        if param.name == "projects":
            assert disk_actions[param.name].option_strings == []
        else:
            assert f"--{param.name.replace('_', '-')}" in disk_actions[param.name].option_strings

    archive_parser = subparsers.choices["archive"]
    archive_actions = {action.dest: action for action in archive_parser._actions}
    for param in REGISTRY["archive"].params():
        assert param.name in archive_actions
        if param.name == "project":
            assert archive_actions[param.name].option_strings == []
        else:
            assert f"--{param.name.replace('_', '-')}" in archive_actions[param.name].option_strings

    restore_parser = subparsers.choices["restore"]
    restore_actions = {action.dest: action for action in restore_parser._actions}
    for param in REGISTRY["restore"].params():
        assert param.name in restore_actions
        assert restore_actions[param.name].option_strings == []

def test_brief_operations_schema_call_and_cli_drift(tmp_path: Path) -> None:
    assert REGISTRY["brief_show"].fn is brief_show
    assert REGISTRY["brief_set"].fn is brief_set
    assert REGISTRY["brief_approve"].fn is brief_approve

    set_op = REGISTRY["brief_set"]
    schema = set_op.input_schema()
    expected_params = list(inspect.signature(brief_set).parameters)
    assert schema["type"] == "object"
    assert schema["required"] == ["project"]
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == expected_params
    assert all(prop.get("description") for prop in schema["properties"].values())

    (tmp_path / "project.json").write_text(
        json.dumps(Project("story", (Take("t1", "take.mov"),)).to_dict())
    )
    created = set_op.call({
        "project": str(tmp_path),
        "point": "Ship one clear message.",
        "audience": "Founders",
        "hook": "Watch this before filming.",
        "ask": "Save this post.",
        "platforms": ["tiktok", "reels"],
        "length_s": 30,
    })
    assert created["schema"] == "yap-studio/brief-result@1"
    assert created["revision"] == 1
    assert created["changed"] is True
    assert created["approved"] is False
    assert created["missing"] == []

    shown = REGISTRY["brief_show"].call({"project": str(tmp_path)})
    assert shown["revision"] == 1
    assert shown["changed"] is False

    approved = REGISTRY["brief_approve"].call({"project": str(tmp_path)})
    assert approved["approved"] is True
    assert approved["changed"] is True
    assert approved["next"] is None

    parser = _parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    brief_parser = subparsers.choices["brief"]
    brief_subparsers = next(
        action for action in brief_parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    set_parser = brief_subparsers.choices["set"]
    actions = {action.dest: action for action in set_parser._actions}
    positionals = [
        action for action in set_parser._actions
        if action.option_strings == [] and action.dest != "help"
    ]
    assert [action.dest for action in positionals] == ["directory"]
    for param in set_op.params():
        if param.name == "project":
            continue
        assert param.name in actions
        assert actions[param.name].option_strings


def test_version_changes_registry_schema_and_signature() -> None:
    op = REGISTRY["version_changes"]
    assert op.fn is changes_report
    assert op.side_effects == (
        "Reads the project's saved versions, feedback batches and review replies. Writes nothing."
    )
    expected_params = list(inspect.signature(changes_report).parameters)
    assert expected_params == ["project", "from_version", "to_version"]
    assert [param.name for param in op.params()] == expected_params
    assert all(param.description for param in op.params())

    schema = op.input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["project"]
    assert schema["additionalProperties"] is False
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in schema["properties"].items()
    } == {
        "project": {"type": "string"},
        "from_version": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "to_version": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
    }


def test_discover_registry_schema_and_cli_subcommands() -> None:
    op = REGISTRY["discover"]
    assert op.fn is discover
    expected = {
        "action": {"type": "string", "enum": ["add", "list", "remove"]},
        "paths": {
            "anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}],
            "default": None,
        },
        "person": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "name": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
        "tile": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None},
    }
    assert list(inspect.signature(discover).parameters) == list(expected)
    schema = op.input_schema()
    assert schema["type"] == "object"
    assert schema["required"] == ["action"]
    assert schema["additionalProperties"] is False
    assert list(schema["properties"]) == list(expected)
    assert all(prop["description"] for prop in schema["properties"].values())
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in schema["properties"].items()
    } == expected


def test_version_rollback_and_mix_registry_schemas_and_cli_drift() -> None:
    rollback_op = REGISTRY["version_rollback"]
    assert rollback_op.fn is version_rollback
    rollback_expected = {
        "project": {"type": "string"},
        "version": {"type": "string"},
    }
    assert list(inspect.signature(version_rollback).parameters) == list(rollback_expected)
    rollback_schema = rollback_op.input_schema()
    assert rollback_schema["type"] == "object"
    assert rollback_schema["required"] == ["project", "version"]
    assert rollback_schema["additionalProperties"] is False
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in rollback_schema["properties"].items()
    } == rollback_expected
    assert all(param.description for param in rollback_op.params())

    mix_op = REGISTRY["version_mix"]
    assert mix_op.fn is version_mix
    nullable_string = {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None}
    mix_expected = {
        "project": {"type": "string"},
        "cut": nullable_string,
        "captions": nullable_string,
        "graphics": nullable_string,
        "style": nullable_string,
        "text_hook": nullable_string,
        "music": nullable_string,
        "grade": nullable_string,
        "allow_dropped": {"type": "boolean", "default": False},
    }
    assert list(inspect.signature(version_mix).parameters) == list(mix_expected)
    mix_schema = mix_op.input_schema()
    assert mix_schema["type"] == "object"
    assert mix_schema["required"] == ["project"]
    assert mix_schema["additionalProperties"] is False
    assert list(mix_schema["properties"]) == list(mix_expected)
    assert {
        name: {key: value for key, value in prop.items() if key != "description"}
        for name, prop in mix_schema["properties"].items()
    } == mix_expected
    assert all(param.description for param in mix_op.params())

    parser = _parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    discover_parser = subparsers.choices["discover"]
    discover_subs = next(
        action
        for action in discover_parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    assert set(discover_subs.choices) == {"add", "list", "remove"}


    versions_parser = subparsers.choices["versions"]
    versions_subparsers = next(
        action for action in versions_parser._actions
        if isinstance(action, argparse._SubParsersAction)
    )
    mix_parser = versions_subparsers.choices["mix"]
    mix_actions = {action.dest: action for action in mix_parser._actions}
    for param in mix_op.params():
        assert param.name in mix_actions
        if param.name == "project":
            assert mix_actions[param.name].option_strings == []
        else:
            assert f"--{param.name.replace('_', '-')}" in mix_actions[param.name].option_strings


def test_media_usage_operations_schema_and_cli_drift() -> None:
    specs = (
        ("media_used", media_used, "used", []),
        ("media_unused", media_unused, "unused", []),
        ("media_where", media_where, "where", ["file"]),
        ("media_backfill", media_backfill, "backfill", []),
    )
    parser = _parser()
    subparsers = next(
        action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
    )
    media_parser = subparsers.choices["media"]
    media_subparsers = next(
        action for action in media_parser._actions if isinstance(action, argparse._SubParsersAction)
    )

    for op_name, fn, subcommand, required in specs:
        op = REGISTRY[op_name]
        assert op.fn is fn
        schema = op.input_schema()
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert schema["required"] == required
        assert list(schema["properties"]) == list(inspect.signature(fn).parameters)
        assert all(prop.get("description") for prop in schema["properties"].values())

        subparser = media_subparsers.choices[subcommand]
        actions = {action.dest: action for action in subparser._actions}
        for param in op.params():
            assert param.name in actions
            action = actions[param.name]
            if param.name in {"file", "projects"}:
                assert action.option_strings == []
            elif param.name == "media_type":
                assert "--type" in action.option_strings
                assert action.choices == param.enum
            else:
                assert f"--{param.name.replace('_', '-')}" in action.option_strings

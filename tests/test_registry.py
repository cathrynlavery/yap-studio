"""Operation registry schema and drift tests."""

from __future__ import annotations

import argparse
import inspect

import pytest

from yap_studio.cli import _parser
from yap_studio.disk import archive, disk, restore
from yap_studio.errors import ValidationError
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

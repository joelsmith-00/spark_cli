"""Tests for Stage 4 action schema, tolerant parser, and safety validator."""

from __future__ import annotations

from pathlib import Path
import pytest

from spark_cli.agent.actions import (
    ACTION_JSON_SCHEMA,
    ActionParseError,
    ActionValidationError,
    ClickAction,
    GotoAction,
    PressKeyAction,
    TypeAction,
    UploadFileAction,
    parse_action,
    validate_action,
)
from spark_cli.agent.snapshot import Snapshot, SnapshotElement


def _sample_snapshot() -> Snapshot:
    return Snapshot(
        title="Sample",
        url="https://example.com",
        elements=[
            SnapshotElement(id=1, tag="button", role="button", label="Submit"),
            SnapshotElement(id=2, tag="input", role="textbox", label="Name"),
            SnapshotElement(id=3, tag="input", role="file", label="Resume"),
        ],
        total_elements=3,
    )


def test_action_json_schema_structure() -> None:
    """Verify ACTION_JSON_SCHEMA uses oneOf with 'action' discriminator."""
    assert ACTION_JSON_SCHEMA["type"] == "object"
    assert ACTION_JSON_SCHEMA["discriminator"] == {"propertyName": "action"}
    assert "oneOf" in ACTION_JSON_SCHEMA
    actions_in_schema = {
        variant["properties"]["action"]["const"]
        for variant in ACTION_JSON_SCHEMA["oneOf"]
    }
    assert actions_in_schema == {
        "goto",
        "click",
        "type",
        "select",
        "press_key",
        "scroll",
        "wait",
        "go_back",
        "new_tab",
        "switch_tab",
        "extract",
        "download",
        "upload_file",
        "fs_list",
        "fs_find",
        "fs_read",
        "fs_copy",
        "fs_move",
        "fs_trash",
        "screenshot",
        "ask_user",
        "finish",
    }


def test_parse_action_tolerant_cases() -> None:
    """Verify parse_action handles fences, trailing commas, single quotes, and prose."""
    # Markdown fence + trailing comma
    raw1 = 'Sure, here is the action:\n```json\n{"action": "click", "id": 1,}\n```'
    act1 = parse_action(raw1)
    assert isinstance(act1, ClickAction)
    assert act1.id == 1

    # Single quotes + trailing comma
    raw2 = "{'action': 'type', 'id': 2, 'text': 'hello', 'submit': true,}"
    act2 = parse_action(raw2)
    assert isinstance(act2, TypeAction)
    assert act2.id == 2
    assert act2.text == "hello"
    assert act2.submit is True

    # Invalid inputs raise ActionParseError
    with pytest.raises(ActionParseError):
        parse_action("no json here")

    with pytest.raises(ActionParseError):
        parse_action('{"action": "unknown_op"}')

    with pytest.raises(ActionParseError):
        parse_action('{"action": "wait", "seconds": 25}')


def test_validate_action_rejects_bad_ids_urls_keys_and_paths(
    tmp_path: Path,
) -> None:
    """Verify validator rejects missing IDs, non-http URLs, bad keys, and disallowed paths."""
    snap = _sample_snapshot()

    # Unknown element ID
    with pytest.raises(ActionValidationError, match="does not exist"):
        validate_action(ClickAction(id=99), snap)

    # Blocked URLs
    for bad_url in ("file:///etc/passwd", "javascript:alert(1)", "data:text/html,hi"):
        with pytest.raises(ActionValidationError, match="Blocked unsafe"):
            validate_action(GotoAction(url=bad_url), snap)

    # Valid http/https URL passes
    validate_action(GotoAction(url="https://example.com"), snap)

    # Bad key name rejected
    with pytest.raises(ActionValidationError, match="Invalid key name"):
        validate_action(PressKeyAction(key="NotARealKeyName"), snap)

    validate_action(PressKeyAction(key="Enter"), snap)
    validate_action(PressKeyAction(key="Control+a"), snap)

    # Disallowed upload path rejected
    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    outside_file = tmp_path / "secret.txt"
    outside_file.write_text("secret", encoding="utf-8")

    with pytest.raises(ActionValidationError, match="outside allowed folders"):
        validate_action(
            UploadFileAction(id=3, path=str(outside_file)),
            snap,
            allowed_upload_dirs=[allowed_dir],
        )

    ok_file = allowed_dir / "ok.txt"
    ok_file.write_text("ok", encoding="utf-8")
    validate_action(
        UploadFileAction(id=3, path=str(ok_file)),
        snap,
        allowed_upload_dirs=[allowed_dir],
    )


def test_validate_action_rejects_typing_into_non_text_roles() -> None:
    """Typing into a button/link/checkbox/radio element must raise ActionValidationError."""
    snap = _sample_snapshot()
    with pytest.raises(ActionValidationError, match="is not a text input"):
        validate_action(TypeAction(id=1, text="hello"), snap)

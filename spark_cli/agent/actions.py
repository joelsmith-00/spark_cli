"""Action schema, tolerant parser, and safety validator for Spark CLI."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import tempfile
from typing import Annotated, Any, Literal, Optional, Sequence, Union
from urllib.parse import urlparse

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from spark_cli.agent.snapshot import Snapshot
from spark_cli.config import get_spark_home


class ActionParseError(ValueError):
    """Raised when raw LLM or user output cannot be parsed into a valid action."""


class ActionValidationError(ValueError):
    """Raised when an action fails safety or snapshot consistency validation."""


class ActionResult(BaseModel):
    """Result returned by the action executor."""

    ok: bool
    message: str
    new_url: Optional[str] = None
    changed: bool = False
    data: Optional[Any] = None


class _ActionMetaMixin(BaseModel):
    """Optional reasoning & sub-goal progress fields allowed on every action."""

    thought: Optional[str] = Field(
        default=None,
        description="Optional brief reasoning (max 25 words).",
    )
    done_subgoal: Optional[int] = Field(
        default=None,
        ge=1,
        description="Optional 1-based sub-goal number completed by this action.",
    )


class GotoAction(_ActionMetaMixin):
    """Navigate the current tab to a URL."""

    action: Literal["goto"] = "goto"
    url: str


class ClickAction(_ActionMetaMixin):
    """Click an interactive element by its snapshot ID."""

    action: Literal["click"] = "click"
    id: int = Field(..., ge=1)


class TypeAction(_ActionMetaMixin):
    """Type text into an input element by its snapshot ID."""

    action: Literal["type"] = "type"
    id: int = Field(..., ge=1)
    text: str
    clear: bool = True
    submit: bool = False


class SelectAction(_ActionMetaMixin):
    """Select an option from a dropdown or listbox element by ID."""

    action: Literal["select"] = "select"
    id: int = Field(..., ge=1)
    option: str


class PressKeyAction(_ActionMetaMixin):
    """Press a keyboard key or key combination."""

    action: Literal["press_key"] = "press_key"
    key: str


class ScrollAction(_ActionMetaMixin):
    """Scroll the current page."""

    action: Literal["scroll"] = "scroll"
    direction: Literal["up", "down", "top", "bottom"] = "down"
    amount: int = Field(default=500, ge=1, le=20000)


class WaitAction(_ActionMetaMixin):
    """Wait up to 10 seconds."""

    action: Literal["wait"] = "wait"
    seconds: float = Field(..., gt=0, le=10)


class GoBackAction(_ActionMetaMixin):
    """Navigate back in browser history."""

    action: Literal["go_back"] = "go_back"


class NewTabAction(_ActionMetaMixin):
    """Open a new browser tab, optionally navigating to a URL."""

    action: Literal["new_tab"] = "new_tab"
    url: Optional[str] = None


class SwitchTabAction(_ActionMetaMixin):
    """Switch active browser tab by zero-based index."""

    action: Literal["switch_tab"] = "switch_tab"
    index: int = Field(..., ge=0)


class ExtractAction(_ActionMetaMixin):
    """Extract visible text or structured table data from the current page."""

    action: Literal["extract"] = "extract"
    what: str


class DownloadAction(_ActionMetaMixin):
    """Click a download trigger by snapshot ID and save the file."""

    action: Literal["download"] = "download"
    id: int = Field(..., ge=1)


class UploadFileAction(_ActionMetaMixin):
    """Attach a local file to a file input by snapshot ID."""

    action: Literal["upload_file"] = "upload_file"
    id: int = Field(..., ge=1)
    path: str


class FsListAction(_ActionMetaMixin):
    """List files and subdirectories inside an allowlisted directory."""

    action: Literal["fs_list"] = "fs_list"
    path: str


class FsFindAction(_ActionMetaMixin):
    """Find files inside an allowlisted directory matching optional filters."""

    action: Literal["fs_find"] = "fs_find"
    path: str
    glob: str = "*"
    ext: Optional[str] = None
    min_size: Optional[str] = None


class FsReadAction(_ActionMetaMixin):
    """Read text from an allowlisted file (bounded size)."""

    action: Literal["fs_read"] = "fs_read"
    path: str
    max_bytes: int = Field(default=32768, ge=1, le=262144)


class FsCopyAction(_ActionMetaMixin):
    """Copy a file within allowlisted roots."""

    action: Literal["fs_copy"] = "fs_copy"
    src: str
    dst: str
    overwrite: bool = False


class FsMoveAction(_ActionMetaMixin):
    """Move a file within allowlisted roots."""

    action: Literal["fs_move"] = "fs_move"
    src: str
    dst: str
    overwrite: bool = False


class FsTrashAction(_ActionMetaMixin):
    """Move an allowlisted file or directory into ~/.spark/trash."""

    action: Literal["fs_trash"] = "fs_trash"
    path: str


class ScreenshotAction(_ActionMetaMixin):
    """Capture a screenshot of the current viewport."""

    action: Literal["screenshot"] = "screenshot"


class AskUserAction(_ActionMetaMixin):
    """Ask the user a question when clarification or manual help is needed."""

    action: Literal["ask_user"] = "ask_user"
    question: str


class FinishAction(_ActionMetaMixin):
    """Signal completion of the task with final status and summary."""

    action: Literal["finish"] = "finish"
    success: bool
    result: str


SparkAction = Annotated[
    Union[
        GotoAction,
        ClickAction,
        TypeAction,
        SelectAction,
        PressKeyAction,
        ScrollAction,
        WaitAction,
        GoBackAction,
        NewTabAction,
        SwitchTabAction,
        ExtractAction,
        DownloadAction,
        UploadFileAction,
        FsListAction,
        FsFindAction,
        FsReadAction,
        FsCopyAction,
        FsMoveAction,
        FsTrashAction,
        ScreenshotAction,
        AskUserAction,
        FinishAction,
    ],
    Field(discriminator="action"),
]

_ACTION_ADAPTER = TypeAdapter(SparkAction)

ACTION_MODELS: tuple[type[BaseModel], ...] = (
    GotoAction,
    ClickAction,
    TypeAction,
    SelectAction,
    PressKeyAction,
    ScrollAction,
    WaitAction,
    GoBackAction,
    NewTabAction,
    SwitchTabAction,
    ExtractAction,
    DownloadAction,
    UploadFileAction,
    FsListAction,
    FsFindAction,
    FsReadAction,
    FsCopyAction,
    FsMoveAction,
    FsTrashAction,
    ScreenshotAction,
    AskUserAction,
    FinishAction,
)


def _build_action_json_schema() -> dict[str, Any]:
    """Construct a flat oneOf JSON Schema with 'action' discriminator for Ollama."""
    variants: list[dict[str, Any]] = []
    for model_cls in ACTION_MODELS:
        raw_schema = model_cls.model_json_schema()
        props = raw_schema.get("properties", {})
        action_default = model_cls.model_fields["action"].default
        props["action"] = {"type": "string", "const": action_default}
        req = list(raw_schema.get("required", []))
        if "action" not in req:
            req.insert(0, "action")
        variants.append(
            {
                "type": "object",
                "title": model_cls.__name__,
                "properties": props,
                "required": req,
                "additionalProperties": False,
            }
        )
    return {
        "type": "object",
        "discriminator": {"propertyName": "action"},
        "oneOf": variants,
    }


ACTION_JSON_SCHEMA: dict[str, Any] = _build_action_json_schema()

VALID_MODIFIERS: frozenset[str] = frozenset(
    {"Control", "ControlOrMeta", "Shift", "Alt", "Meta"}
)

VALID_NAMED_KEYS: frozenset[str] = frozenset(
    {
        "Enter",
        "Tab",
        "Escape",
        "Backspace",
        "Delete",
        "Insert",
        "Space",
        " ",
        "ArrowUp",
        "ArrowDown",
        "ArrowLeft",
        "ArrowRight",
        "Home",
        "End",
        "PageUp",
        "PageDown",
        "CapsLock",
        "ContextMenu",
        *(f"F{i}" for i in range(1, 13)),
        *(f"Digit{i}" for i in range(10)),
        *(f"Key{chr(c)}" for c in range(ord("A"), ord("Z") + 1)),
    }
)


def _strip_markdown_fences(text: str) -> str:
    """Remove surrounding markdown code fences if present."""
    cleaned = text.strip()
    fence_match = re.search(
        r"```(?:json|JSON|javascript|js)?\s*\n?(.*?)\n?```",
        cleaned,
        flags=re.DOTALL,
    )
    if fence_match:
        return fence_match.group(1).strip()
    return cleaned


def _extract_first_json_object(text: str) -> str:
    """Extract the first balanced {...} JSON object substring from text."""
    start = text.find("{")
    if start == -1:
        raise ActionParseError("No JSON object found in output.")

    depth = 0
    in_string: Optional[str] = None
    escaped = False

    for idx in range(start, len(text)):
        ch = text[idx]
        if escaped:
            escaped = False
            continue
        if in_string is not None:
            if ch == "\\":
                escaped = True
            elif ch == in_string:
                in_string = None
            continue
        if ch in ('"', "'"):
            in_string = ch
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]

    raise ActionParseError("Unclosed JSON object in output.")


def _remove_trailing_commas(text: str) -> str:
    """Strip trailing commas before '}' or ']' outside quoted strings."""
    return re.sub(r",\s*([}\]])", r"\1", text)


def _parse_dict_tolerantly(obj_str: str) -> dict[str, Any]:
    """Parse a JSON-like string into a Python dict, tolerating trailing commas and single quotes."""
    fixed = _remove_trailing_commas(obj_str)
    try:
        parsed = json.loads(fixed)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # Fallback for single-quoted dicts or JSON literals mixed with Python syntax
    py_compatible = re.sub(r"\btrue\b", "True", fixed)
    py_compatible = re.sub(r"\bfalse\b", "False", py_compatible)
    py_compatible = re.sub(r"\bnull\b", "None", py_compatible)
    try:
        parsed_py = ast.literal_eval(py_compatible)
        if isinstance(parsed_py, dict):
            return parsed_py
    except Exception as exc:
        raise ActionParseError(f"Invalid JSON action syntax: {exc}") from exc

    raise ActionParseError("Parsed action must be a JSON object.")


def parse_action(raw: str) -> SparkAction:
    """Tolerantly parse raw model/CLI text into a validated SparkAction.

    Strips markdown fences, extracts the first JSON object, fixes trailing
    commas and single quotes, and validates against SparkAction.
    """
    if not raw or not raw.strip():
        raise ActionParseError("Action input is empty.")

    stripped = _strip_markdown_fences(raw)
    obj_str = _extract_first_json_object(stripped)
    data = _parse_dict_tolerantly(obj_str)

    try:
        return _ACTION_ADAPTER.validate_python(data)
    except ValidationError as exc:
        raise ActionParseError(f"Invalid action fields: {exc}") from exc


def is_valid_http_url(url: str) -> bool:
    """Return True if URL uses http/https or is a schemeless web host."""
    cleaned = (url or "").strip()
    if not cleaned:
        return False

    lowered = cleaned.lower()
    blocked_prefixes = ("file:", "javascript:", "data:", "vbscript:", "about:", "ftp:")
    if lowered.startswith(blocked_prefixes):
        return False

    if "://" in cleaned:
        parsed = urlparse(cleaned)
        return parsed.scheme.lower() in ("http", "https") and bool(parsed.netloc)

    # Reject unknown URI schemes like custom:payload
    if ":" in cleaned.split("/", 1)[0]:
        host_part, port_part = cleaned.split("/", 1)[0].split(":", 1)
        if not port_part.isdigit():
            return False

    return True


def is_valid_key_name(key: str) -> bool:
    """Validate single key names and Modifier+Key combinations."""
    cleaned = (key or "").strip()
    if not cleaned:
        return False

    parts = cleaned.split("+")
    if len(parts) > 1:
        *mods, main_key = parts
        if not all(m in VALID_MODIFIERS for m in mods):
            return False
    else:
        main_key = parts[0]

    if main_key in VALID_NAMED_KEYS:
        return True
    if len(main_key) == 1 and main_key.isprintable():
        return True
    return False


def get_default_allowed_upload_dirs() -> tuple[Path, ...]:
    """Return default safe directories allowed for upload_file paths."""
    return (
        Path.cwd().resolve(),
        (Path.home() / "Downloads").resolve(),
        (Path.home() / "Documents").resolve(),
        get_spark_home().resolve(),
        Path(tempfile.gettempdir()).resolve(),
        Path("/tmp").resolve(),
    )


def validate_action(
    action: SparkAction,
    snapshot: Snapshot,
    allowed_upload_dirs: Optional[Sequence[Path]] = None,
) -> None:
    """Validate an action against the current snapshot and safety constraints.

    Raises:
        ActionValidationError: If IDs, URLs, keys, or upload paths are invalid.
    """
    valid_ids = snapshot.element_ids

    if isinstance(action, (ClickAction, TypeAction, SelectAction, DownloadAction, UploadFileAction)):
        if action.id not in valid_ids:
            valid_hint = (
                f"1..{max(valid_ids)}" if valid_ids else "none on current page"
            )
            raise ActionValidationError(
                f"Element ID {action.id} does not exist in the current snapshot (valid IDs: {valid_hint})."
            )

    if isinstance(action, TypeAction):
        el = snapshot.get_element(action.id)
        if (
            el is not None
            and el.role in ("button", "link", "checkbox", "radio", "option", "menuitem", "tab")
            and el.tag not in ("input", "textarea")
        ):
            raise ActionValidationError(
                f"Element [{action.id}] ({el.role} '{el.label}') is not a text input. "
                "Use 'click' on buttons/links or pick a textbox ID."
            )

    if isinstance(action, GotoAction):
        if not is_valid_http_url(action.url):
            raise ActionValidationError(
                f"Blocked unsafe or invalid URL '{action.url}'. Only http:// and https:// URLs are allowed."
            )

    if isinstance(action, NewTabAction) and action.url is not None:
        if not is_valid_http_url(action.url):
            raise ActionValidationError(
                f"Blocked unsafe or invalid tab URL '{action.url}'. Only http:// and https:// URLs are allowed."
            )

    if isinstance(action, PressKeyAction):
        if not is_valid_key_name(action.key):
            raise ActionValidationError(
                f"Invalid key name '{action.key}'. Use Playwright key names like Enter, Tab, Escape, ArrowDown, or Control+a."
            )

    if isinstance(action, UploadFileAction):
        resolved = Path(action.path).expanduser().resolve()
        allowed = (
            tuple(Path(p).expanduser().resolve() for p in allowed_upload_dirs)
            if allowed_upload_dirs is not None
            else get_default_allowed_upload_dirs()
        )
        in_allowed = any(
            resolved == root or root in resolved.parents for root in allowed
        )
        if not in_allowed:
            raise ActionValidationError(
                f"Upload path '{action.path}' is outside allowed folders."
            )
        if not resolved.exists() or not resolved.is_file():
            raise ActionValidationError(
                f"Upload file does not exist: '{action.path}'."
            )

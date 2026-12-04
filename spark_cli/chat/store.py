"""Chat transcript storage, rolling history compaction, and YAML recipe export."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import re
from typing import Any, Optional
import uuid

from pydantic import BaseModel, Field
import yaml

from spark_cli.agent.runlog import load_run
from spark_cli.agent.snapshot import estimate_tokens
from spark_cli.config import ensure_spark_home, get_recipes_dir, get_spark_home
from spark_cli.safety.secrets import redact_secrets, scan_text_for_secrets

MAX_RECENT_TURNS = 6
MAX_SUMMARY_TOKENS = 600


class ChatTurn(BaseModel):
    """Single user -> assistant turn recorded inside a persistent Spark chat."""

    turn: int
    user: str
    assistant: str
    url: str = ""
    success: bool = True
    steps: int = 0
    run_id: Optional[str] = None
    plan: list[str] = Field(default_factory=list)
    actions_summary: list[str] = Field(default_factory=list)
    undo_noted: bool = False
    interrupted: bool = False
    timestamp: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )


class ChatSessionState(BaseModel):
    """Serializable persistent chat state stored under ~/.spark/chats/<chat_id>/."""

    chat_id: str
    profile: str = "default"
    start_url: Optional[str] = None
    last_url: Optional[str] = None
    summary: str = ""
    turns: list[ChatTurn] = Field(default_factory=list)
    created_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )
    updated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )


def generate_chat_id() -> str:
    """Create a sortable unique identifier for a chat session."""
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{stamp}_{uuid.uuid4().hex[:6]}"


def get_chats_dir() -> Path:
    """Return ~/.spark/chats/ and ensure it exists."""
    ensure_spark_home()
    chats_dir = get_spark_home() / "chats"
    chats_dir.mkdir(parents=True, exist_ok=True)
    return chats_dir


def sanitize_chat_text(text: str) -> str:
    """Redact credentials, API tokens, and card/OTP patterns from chat text."""
    if not text:
        return ""
    cleaned = redact_secrets(text)
    if scan_text_for_secrets(cleaned):
        cleaned = redact_secrets(cleaned)
    return cleaned


def create_chat_state(
    *,
    profile: str = "default",
    start_url: Optional[str] = None,
    chat_id: Optional[str] = None,
) -> ChatSessionState:
    """Create and persist a fresh ChatSessionState."""
    cid = chat_id or generate_chat_id()
    state = ChatSessionState(
        chat_id=cid,
        profile=profile,
        start_url=start_url,
        last_url=start_url,
    )
    save_chat(state)
    return state


def compact_chat_history(
    state: ChatSessionState,
    *,
    max_recent: int = MAX_RECENT_TURNS,
    max_summary_tokens: int = MAX_SUMMARY_TOKENS,
) -> None:
    """Roll older turns beyond ``max_recent`` into a bounded redacted summary."""
    for turn in state.turns:
        turn.user = sanitize_chat_text(turn.user)
        turn.assistant = sanitize_chat_text(turn.assistant)
        turn.actions_summary = [sanitize_chat_text(a) for a in turn.actions_summary]

    if len(state.turns) <= max_recent:
        return

    older_turns = state.turns[:-max_recent]
    lines: list[str] = []
    if state.summary.strip():
        for existing_line in state.summary.splitlines():
            s = existing_line.strip()
            if s and not s.startswith("..."):
                lines.append(s)

    seen_turn_prefixes = {
        line.split(":", 1)[0].strip() for line in lines if ":" in line
    }
    for t in older_turns:
        prefix = f"- Turn {t.turn}"
        if prefix in seen_turn_prefixes:
            continue
        status = "undo-noted" if t.undo_noted else ("interrupted" if t.interrupted else ("ok" if t.success else "failed"))
        url_note = f" @ {t.url}" if t.url else ""
        user_snip = sanitize_chat_text(t.user).replace("\n", " ")[:90]
        ans_snip = sanitize_chat_text(t.assistant).replace("\n", " ")[:110]
        lines.append(f"{prefix} [{status}{url_note}]: '{user_snip}' -> '{ans_snip}'")
        seen_turn_prefixes.add(prefix)

    # Enforce strict token cap (~600 tokens) by dropping oldest condensed lines first
    while lines and estimate_tokens("\n".join(lines)) > max_summary_tokens:
        if len(lines) == 1:
            # Truncate single oversized line gracefully
            max_chars = max(80, max_summary_tokens * 3)
            lines[0] = lines[0][:max_chars] + "..."
            break
        lines.pop(0)
        if lines and not lines[0].startswith("..."):
            lines[0] = "... (earlier turns condensed)\n" + lines[0]

    state.summary = sanitize_chat_text("\n".join(lines))


def build_chat_hints(
    state: ChatSessionState,
    current_url: Optional[str] = None,
    *,
    max_recent: int = MAX_RECENT_TURNS,
) -> list[str]:
    """Build compact, redacted conversation context hints for the next turn."""
    hints: list[str] = []
    if current_url and current_url != "about:blank":
        hints.append(f"[Chat Current Page] {current_url}")

    if state.summary.strip():
        hints.append(f"[Chat Earlier Summary]\n{sanitize_chat_text(state.summary)}")

    recent = state.turns[-max_recent:]
    if recent:
        recent_lines = []
        for t in recent:
            tag = " [UNDO-NOTED: user asked not to rely on this step]" if t.undo_noted else ""
            u = sanitize_chat_text(t.user).replace("\n", " ")[:120]
            a = sanitize_chat_text(t.assistant).replace("\n", " ")[:150]
            recent_lines.append(f"Turn {t.turn}{tag}: User='{u}' | Result='{a}'")
        hints.append("[Recent Chat Turns]\n" + "\n".join(recent_lines))

    return hints


def _render_transcript_markdown(state: ChatSessionState) -> str:
    """Render a clean human-readable Markdown transcript with secrets redacted."""
    lines = [
        f"# Spark Chat `{state.chat_id}`",
        "",
        f"- Profile: `{state.profile}`",
        f"- Created: `{state.created_at}`",
        f"- Updated: `{state.updated_at}`",
        f"- Last URL: `{state.last_url or ''}`",
        "",
    ]
    if state.summary.strip():
        lines.extend(["## Condensed Earlier Summary", "", sanitize_chat_text(state.summary), ""])

    lines.append("## Turns")
    lines.append("")
    for t in state.turns:
        status = "OK" if t.success else ("INTERRUPTED" if t.interrupted else "FAILED")
        undo = " (UNDO NOTED)" if t.undo_noted else ""
        lines.append(f"### Turn {t.turn} [{status}{undo}]")
        if t.url:
            lines.append(f"- URL: `{t.url}`")
        if t.run_id:
            lines.append(f"- Run ID: `{t.run_id}`")
        lines.append(f"- **User:** {sanitize_chat_text(t.user)}")
        lines.append(f"- **Spark:** {sanitize_chat_text(t.assistant)}")
        lines.append("")

    return "\n".join(lines)


def save_chat(state: ChatSessionState) -> Path:
    """Persist chat state and Markdown transcript into ~/.spark/chats/<chat_id>/."""
    state.updated_at = datetime.now().isoformat(timespec="seconds")
    state.summary = sanitize_chat_text(state.summary)
    for t in state.turns:
        t.user = sanitize_chat_text(t.user)
        t.assistant = sanitize_chat_text(t.assistant)
        t.actions_summary = [sanitize_chat_text(a) for a in t.actions_summary]

    chat_dir = get_chats_dir() / state.chat_id
    chat_dir.mkdir(parents=True, exist_ok=True)
    chat_file = chat_dir / "chat.json"
    chat_file.write_text(state.model_dump_json(indent=2), encoding="utf-8")
    (chat_dir / "transcript.md").write_text(
        _render_transcript_markdown(state), encoding="utf-8"
    )
    return chat_dir


def load_chat(chat_id: str) -> ChatSessionState:
    """Load a previously saved ChatSessionState from ~/.spark/chats/<chat_id>/."""
    clean_id = Path(chat_id).name
    if not clean_id or clean_id != chat_id:
        raise ValueError(f"Invalid chat ID '{chat_id}'.")
    chat_file = get_chats_dir() / clean_id / "chat.json"
    if not chat_file.exists():
        raise FileNotFoundError(f"Chat '{chat_id}' not found in {get_chats_dir()}.")
    data = json.loads(chat_file.read_text(encoding="utf-8"))
    return ChatSessionState(**data)


def list_chats(limit: int = 20) -> list[dict[str, Any]]:
    """Return metadata for recent chat sessions ordered newest first."""
    chats_dir = get_chats_dir()
    dirs = sorted(
        [d for d in chats_dir.iterdir() if d.is_dir() and (d / "chat.json").exists()],
        key=lambda p: p.name,
        reverse=True,
    )
    out: list[dict[str, Any]] = []
    for cdir in dirs[:limit]:
        try:
            data = json.loads((cdir / "chat.json").read_text(encoding="utf-8"))
            turns = data.get("turns", [])
            last_user = turns[-1].get("user", "") if turns else ""
            out.append(
                {
                    "chat_id": data.get("chat_id", cdir.name),
                    "created_at": data.get("created_at", ""),
                    "updated_at": data.get("updated_at", ""),
                    "profile": data.get("profile", "default"),
                    "turns": len(turns),
                    "last_url": data.get("last_url") or "",
                    "last_message": sanitize_chat_text(str(last_user))[:80],
                    "chat_dir": str(cdir),
                }
            )
        except Exception:
            continue
    return out


def _safe_recipe_slug(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not slug:
        raise ValueError("Recipe name must contain letters or digits.")
    return slug


def save_chat_as_recipe(state: ChatSessionState, recipe_name: str) -> Path:
    """Export recorded chat browser steps into a valid YAML recipe in ~/.spark/recipes/."""
    from spark_cli.recipes.loader import validate_yaml_recipe_file

    slug = _safe_recipe_slug(recipe_name)
    recipes_dir = get_recipes_dir()
    recipes_dir.mkdir(parents=True, exist_ok=True)
    out_path = recipes_dir / f"{slug}.yaml"

    steps_out: list[dict[str, Any]] = []
    target_url = state.last_url or state.start_url or "https://example.com"
    seen_initial_goto = False

    for turn in state.turns:
        if turn.undo_noted or not turn.run_id:
            continue
        try:
            run_data = load_run(turn.run_id)
        except FileNotFoundError:
            continue

        for entry in run_data.get("steps", []):
            action_dict = entry.get("action") or {}
            res = entry.get("result") or {}
            if not res.get("ok", True):
                continue
            kind = str(action_dict.get("action") or "")
            step_idx = len(steps_out) + 1
            if kind == "goto" and action_dict.get("url"):
                seen_initial_goto = True
                steps_out.append(
                    {
                        "name": f"Go to page ({step_idx})",
                        "action": "goto",
                        "url": str(action_dict["url"]),
                    }
                )
            elif kind == "click":
                label = sanitize_chat_text(str(action_dict.get("label") or action_dict.get("thought") or "element"))[:48]
                steps_out.append(
                    {
                        "name": f"Click {label or 'element'} ({step_idx})",
                        "action": "click",
                        "locator": {"text": label} if label else {"selector": "button, a"},
                        "fallback_goal": sanitize_chat_text(turn.user)[:120],
                    }
                )
            elif kind == "type":
                raw_text = str(action_dict.get("text") or "")
                # Never embed redacted/secret values inside a saved recipe
                if raw_text == "[REDACTED]" or scan_text_for_secrets(raw_text):
                    raw_text = ""
                label = sanitize_chat_text(str(action_dict.get("label") or "input"))[:48]
                steps_out.append(
                    {
                        "name": f"Fill {label or 'field'} ({step_idx})",
                        "action": "type",
                        "locator": {"label": label} if label else {"selector": "input, textarea"},
                        "text": sanitize_chat_text(raw_text),
                        "fallback_goal": sanitize_chat_text(turn.user)[:120],
                    }
                )
            elif kind == "select" and action_dict.get("option"):
                label = sanitize_chat_text(str(action_dict.get("label") or "select"))[:48]
                steps_out.append(
                    {
                        "name": f"Select {action_dict['option']} ({step_idx})",
                        "action": "select",
                        "locator": {"label": label} if label else {"selector": "select"},
                        "option": sanitize_chat_text(str(action_dict["option"])),
                    }
                )
            elif kind == "extract":
                steps_out.append(
                    {
                        "name": f"Extract page content ({step_idx})",
                        "action": "extract",
                        "what": str(action_dict.get("what") or "text"),
                    }
                )

    if not steps_out:
        steps_out = [
            {
                "name": "Open target URL",
                "action": "goto",
                "url": "{url}",
            },
            {
                "name": "Extract page summary",
                "action": "extract",
                "what": "text",
            },
        ]
    elif not seen_initial_goto and target_url:
        steps_out.insert(
            0,
            {
                "name": "Open target URL",
                "action": "goto",
                "url": "{url}",
            },
        )

    yaml_payload: dict[str, Any] = {
        "name": slug,
        "description": f"Replayable workflow saved from chat {state.chat_id}",
        "keywords": [slug.replace("-", " ")],
        "inputs": [
            {
                "name": "url",
                "type": "str",
                "description": "Target page URL",
                "default": target_url,
                "required": False,
            }
        ],
        "steps": steps_out[:20],
    }

    out_path.write_text(
        yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    # Verify schema integrity immediately
    validate_yaml_recipe_file(out_path)
    return out_path

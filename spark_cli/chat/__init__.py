"""Persistent multi-turn browser chat mode for Spark CLI."""

from spark_cli.chat.manager import (
    CHAT_SLASH_COMMANDS,
    ChatRunner,
    run_chat_session,
)
from spark_cli.chat.store import (
    ChatSessionState,
    ChatTurn,
    build_chat_hints,
    compact_chat_history,
    create_chat_state,
    get_chats_dir,
    list_chats,
    load_chat,
    sanitize_chat_text,
    save_chat,
    save_chat_as_recipe,
)

__all__ = [
    "CHAT_SLASH_COMMANDS",
    "ChatRunner",
    "ChatSessionState",
    "ChatTurn",
    "build_chat_hints",
    "compact_chat_history",
    "create_chat_state",
    "get_chats_dir",
    "list_chats",
    "load_chat",
    "run_chat_session",
    "sanitize_chat_text",
    "save_chat",
    "save_chat_as_recipe",
]

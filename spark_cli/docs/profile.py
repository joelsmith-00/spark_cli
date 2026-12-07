"""Local user profile stored strictly at ~/.spark/user_profile.yaml."""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

from pydantic import BaseModel
from rich import box
from rich.console import Console
from rich.panel import Panel
import yaml

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.ui.theme import CYAN, GREEN, PURPLE, YELLOW, create_console


class UserProfile(BaseModel):
    """Personal sender metadata stored only locally in ~/.spark/user_profile.yaml."""

    full_name: str = ""
    designation: str = ""
    organization: str = ""
    phone: str = ""
    city: str = ""

    def is_populated(self) -> bool:
        return bool(self.full_name.strip())


def get_user_profile_path() -> Path:
    """Return path to ~/.spark/user_profile.yaml."""
    ensure_spark_home()
    return get_spark_home() / "user_profile.yaml"


def load_user_profile() -> UserProfile:
    """Load local UserProfile from ~/.spark/user_profile.yaml without logging it."""
    path = get_user_profile_path()
    if not path.exists():
        return UserProfile()
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return UserProfile()
        return UserProfile(**{k: str(v or "").strip() for k, v in raw.items() if k in UserProfile.model_fields})
    except Exception:
        return UserProfile()


def save_user_profile(profile: UserProfile) -> Path:
    """Save UserProfile strictly to local ~/.spark/user_profile.yaml."""
    path = get_user_profile_path()
    clean = {k: str(v or "").strip() for k, v in profile.model_dump().items()}
    path.write_text(
        yaml.safe_dump(clean, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return path


def profile_redaction_values() -> list[str]:
    """Return non-empty profile values to mask from run logs and RAG memory."""
    path = get_spark_home() / "user_profile.yaml"
    if not path.exists():
        return []
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(raw, dict):
            return []
        vals: list[str] = []
        for k in ("full_name", "designation", "organization", "phone", "city"):
            val = str(raw.get(k) or "").strip()
            if len(val) >= 3:
                vals.append(val)
        return sorted(vals, key=len, reverse=True)
    except Exception:
        return []


def run_profile_setup(
    *,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> UserProfile:
    """Interactive setup asking once for user profile fields."""
    out_console = console or create_console()
    prompt_call = input_fn or input
    existing = load_user_profile()

    out_console.print(
        Panel(
            "Stored locally at [cyan]~/.spark/user_profile.yaml[/cyan] only.\n"
            "Never committed, never added to RAG, and masked in run logs.",
            title=f"[bold {YELLOW}]⚡ Spark User Profile Setup[/]",
            border_style=PURPLE,
        )
    )

    def _ask(label: str, current: str, required: bool = False) -> str:
        suffix = f" [{current}]" if current else (" (required)" if required else " (optional)")
        while True:
            try:
                ans = prompt_call(f"{label}{suffix}: ").strip()
            except (EOFError, KeyboardInterrupt):
                return current
            if not ans and current:
                return current
            if not ans and required:
                out_console.print(f"[{YELLOW}]{label} is required.[/]")
                continue
            return ans

    profile = UserProfile(
        full_name=_ask("Full name", existing.full_name, required=True),
        designation=_ask("Designation / Role", existing.designation),
        organization=_ask("Department / Organization", existing.organization),
        phone=_ask("Phone", existing.phone),
        city=_ask("City", existing.city),
    )
    path = save_user_profile(profile)
    out_console.print(f"[{GREEN}]✔ Saved local user profile:[/] {path}")
    return profile


def run_profile_edit(
    *,
    console: Optional[Console] = None,
    input_fn: Optional[Callable[[str], str]] = None,
) -> UserProfile:
    """Edit an existing local user profile interactively."""
    return run_profile_setup(console=console, input_fn=input_fn)


def render_profile_panel(profile: UserProfile, console: Console) -> None:
    """Display the saved local user profile cleanly."""
    if not profile.is_populated() and not any(
        [profile.designation, profile.organization, profile.phone, profile.city]
    ):
        console.print(
            f"[{YELLOW}]No user profile saved yet.[/] Run [cyan]spark profile setup[/cyan]."
        )
        return

    body = "\n".join(
        [
            f"[bold {CYAN}]Full Name:[/] {profile.full_name or '-'}",
            f"[bold {CYAN}]Designation:[/] {profile.designation or '-'}",
            f"[bold {CYAN}]Department / Org:[/] {profile.organization or '-'}",
            f"[bold {CYAN}]Phone:[/] {profile.phone or '-'}",
            f"[bold {CYAN}]City:[/] {profile.city or '-'}",
        ]
    )
    console.print(
        Panel(
            body,
            title=f"[bold {YELLOW}]⚡ Local User Profile (~/.spark/user_profile.yaml)[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            padding=(0, 2),
        )
    )

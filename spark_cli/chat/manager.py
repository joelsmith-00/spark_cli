"""Persistent multi-turn browser chat runner (``spark chat``)."""

from __future__ import annotations

import asyncio
from pathlib import Path
import re
import shlex
import signal
import sys
from typing import Any, Callable, Iterable, Optional

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import Completer, Completion
from prompt_toolkit.document import Document
from prompt_toolkit.filters import has_completions
from prompt_toolkit.formatted_text import FormattedText
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings, KeyPressEvent
from prompt_toolkit.layout.containers import (
    ConditionalContainer,
    FloatContainer,
    HSplit,
    Window,
)
from prompt_toolkit.output import ColorDepth
from prompt_toolkit.styles import Style
from prompt_toolkit.widgets import Frame
from prompt_toolkit.widgets.base import Border
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from spark_cli.agent.actions import GotoAction
from spark_cli.agent.loop import run_task
from spark_cli.agent.planner import create_plan
from spark_cli.agent.runlog import load_run
from spark_cli.agent.snapshot import take_snapshot
from spark_cli.browser.session import BrowserSession
from spark_cli.chat.store import (
    ChatSessionState,
    ChatTurn,
    build_chat_hints,
    compact_chat_history,
    create_chat_state,
    load_chat,
    sanitize_chat_text,
    save_chat,
    save_chat_as_recipe,
)
from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.providers import BaseProvider, get_provider
from spark_cli.recipes.registry import match_recipe
from spark_cli.recipes.runner import try_route_and_run_recipe
from spark_cli.safety.audit import is_stop_requested, log_audit_event
from spark_cli.safety.policy import is_denied_url, load_domain_policy
from spark_cli.safety.risk import RiskLevel, classify
from spark_cli.ui.theme import (
    CYAN,
    DIM_GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    YELLOW,
    create_console,
    is_no_color,
    is_truecolor,
)

URL_RE = re.compile(r"https?://[^\s'\"<>]+", re.IGNORECASE)

CHAT_SLASH_COMMANDS: dict[str, str] = {
    "/snap": "Inspect current page snapshot elements & text",
    "/url": "Print current page URL and title",
    "/tabs": "List open browser tabs (or /tabs <n> to switch)",
    "/back": "Navigate back in browser history",
    "/undo-note": "Mark the last turn as undone in chat context",
    "/plan": "Show last turn's plan (or /plan <task> to preview)",
    "/save": "Save session steps as a replayable YAML recipe (/save <name>)",
    "/letter": "Write a formal letter (/letter <request> [--local] [--yes])",
    "/where": "Locate files in local index (/where <description>)",
    "/new-tab": "Open a new browser tab (/new-tab [url])",
    "/close": "Close the current browser tab",
    "/help": "Show chat slash commands",
    "/exit": "Save transcript, close browser, and exit chat",
}


class ChatSlashCompleter(Completer):
    """Autocomplete dropdown for ``spark chat`` slash commands."""

    def get_completions(
        self, document: Document, complete_event: Any
    ) -> Iterable[Completion]:
        text = document.text_before_cursor
        if not text.startswith("/"):
            return
        parts = text.split(" ")
        if len(parts) <= 1:
            typed = parts[0].lower()
            for cmd, desc in CHAT_SLASH_COMMANDS.items():
                if cmd.startswith(typed):
                    yield Completion(
                        cmd,
                        start_position=-len(parts[0]),
                        display_meta=desc,
                    )


def _create_chat_prompt_session(history_path: Path) -> PromptSession[str]:
    """Create a prompt_toolkit session matching Stage 2.5 styling."""
    kb = KeyBindings()

    @kb.add("c-c")
    def _clear_line(event: KeyPressEvent) -> None:
        buf = event.app.current_buffer
        if buf.text:
            buf.reset()
        else:
            event.app.exit(exception=KeyboardInterrupt)

    @kb.add("c-d")
    def _eof(event: KeyPressEvent) -> None:
        event.app.exit(exception=EOFError)

    no_color = is_no_color()
    if no_color:
        style = Style.from_dict(
            {
                "prompt": "bold",
                "placeholder": "",
                "frame.border": "",
                "completion-menu": "",
                "completion-menu.completion": "",
                "completion-menu.completion.current": "reverse",
            }
        )
        color_depth = ColorDepth.DEPTH_1_BIT
    else:
        style = Style.from_dict(
            {
                "prompt": f"bold {CYAN}",
                "placeholder": f"{DIM_GRAY} italic",
                "frame.border": PURPLE,
                "completion-menu": "bg:#161822 #e6e8f0",
                "completion-menu.completion": "bg:#161822 #e6e8f0",
                "completion-menu.completion.current": f"bg:{PURPLE} #ffffff bold",
                "completion-menu.meta.completion": f"bg:#161822 {DIM_GRAY}",
                "completion-menu.meta.completion.current": f"bg:{PURPLE} {YELLOW}",
                "scrollbar.background": "bg:#161822",
                "scrollbar.button": f"bg:{PURPLE}",
            }
        )
        color_depth = ColorDepth.DEPTH_24_BIT if is_truecolor() else ColorDepth.DEPTH_8_BIT

    pt_session: PromptSession[str] = PromptSession(
        message=FormattedText([("class:prompt", " chat ❯ ")]),
        placeholder=FormattedText(
            [("class:placeholder", "Ask Spark to inspect, click, fill, or / for commands")]
        ),
        history=FileHistory(str(history_path)),
        completer=ChatSlashCompleter(),
        complete_while_typing=True,
        reserve_space_for_menu=0,
        key_bindings=kb,
        style=style,
        color_depth=color_depth,
    )

    root_children = getattr(pt_session.layout.container, "children", [])
    if root_children:
        first = root_children[0]
        fc = getattr(first, "alternative_content", None)
        if isinstance(fc, FloatContainer):
            framed = Frame(fc.content).__pt_container__()
            fc.content = HSplit(
                [
                    framed,
                    ConditionalContainer(Window(height=6), filter=has_completions),
                ]
            )
            corner_map = {
                Border.TOP_LEFT: "╭",
                Border.TOP_RIGHT: "╮",
                Border.BOTTOM_LEFT: "╰",
                Border.BOTTOM_RIGHT: "╯",
            }
            for win in pt_session.layout.find_all_windows():
                ch = getattr(win, "char", None)
                if ch in corner_map:
                    win.char = corner_map[ch]

    return pt_session


def _extract_explicit_url(text: str) -> Optional[str]:
    match = URL_RE.search(text or "")
    if not match:
        return None
    return match.group(0).rstrip(".,);")


class ChatRunner:
    """Interactive persistent browser chat controller."""

    def __init__(
        self,
        *,
        state: ChatSessionState,
        session: BrowserSession,
        provider: BaseProvider,
        config: SparkConfig,
        console: Console,
        max_steps: int = 15,
        yolo: bool = False,
        no_dashboard: bool = True,
        no_recipe: bool = False,
    ) -> None:
        self.state = state
        self.session = session
        self.provider = provider
        self.config = config
        self.console = console
        self.max_steps = max_steps
        self.yolo = yolo
        self.no_dashboard = no_dashboard
        self.no_recipe = no_recipe
        self.domain_policy = load_domain_policy()

    def _current_url(self) -> str:
        try:
            url = self.session.page.url or ""
            return "" if url == "about:blank" else url
        except Exception:
            return self.state.last_url or ""

    def _check_url_safety(self, target_url: str, *, action_label: str = "goto") -> bool:
        risk = classify(GotoAction(url=target_url), url=target_url)
        if is_denied_url(target_url, self.domain_policy) or risk.level == RiskLevel.BLOCKED:
            reason = (
                f"URL '{target_url}' blocked by deny_domains safety policy."
                if is_denied_url(target_url, self.domain_policy)
                else risk.reason
            )
            log_audit_event(
                f"chat_{self.state.chat_id}",
                f"{action_label} {target_url}",
                RiskLevel.BLOCKED.value,
                "blocked",
                reason,
                url=target_url,
            )
            self.console.print(f"[bold {RED}]✘ Blocked:[/] {reason}")
            return False
        return True

    def _print_help(self) -> None:
        table = Table(
            title=f"[bold {YELLOW}]⚡ Spark Chat Commands[/]",
            box=box.ROUNDED,
            border_style=PURPLE,
            header_style=f"bold {YELLOW}",
            padding=(0, 1),
            title_justify="left",
        )
        table.add_column("Command", style=f"bold {CYAN}", min_width=18)
        table.add_column("Description")
        for cmd, desc in CHAT_SLASH_COMMANDS.items():
            table.add_row(cmd, desc)
        self.console.print(table)

    async def handle_slash_command(self, line: str) -> bool:
        """Execute a chat slash command. Returns False if chat should exit."""
        try:
            tokens = shlex.split(line.strip())
        except ValueError:
            tokens = line.strip().split()
        if not tokens:
            return True

        cmd = tokens[0].lower()
        args = tokens[1:]

        if cmd in ("/exit", "/quit"):
            save_chat(self.state)
            self.console.print(
                f"[{CYAN}]Chat saved ({self.state.chat_id}). Goodbye! ⚡[/]"
            )
            return False

        if cmd == "/help":
            self._print_help()
            return True

        if cmd == "/url":
            info = await self.session.get_page_info()
            self.console.print(
                f"[bold {CYAN}]URL:[/] {info.get('url', '')}  "
                f"[{DIM_GRAY}]Title: {info.get('title', '')}[/]"
            )
            return True

        if cmd == "/snap":
            snap = await take_snapshot(self.session.page, include_screenshot=False)
            lines = [
                f"[bold {CYAN}]URL:[/] {snap.url}",
                f"[bold {CYAN}]Title:[/] {snap.title}",
                f"[bold {CYAN}]Elements:[/] {len(snap.elements)}",
                "",
            ]
            for el in snap.elements[:25]:
                label = sanitize_chat_text(el.label or el.value or "")
                lines.append(
                    f"  [bold {YELLOW}][{el.id}][/] <{el.role}> {label[:60]}"
                )
            if len(snap.elements) > 25:
                lines.append(f"  [dim]... and {len(snap.elements) - 25} more elements[/dim]")
            self.console.print(
                Panel(
                    "\n".join(lines),
                    title=f"[bold {YELLOW}]⚡ Page Snapshot[/]",
                    border_style=PURPLE,
                )
            )
            return True

        if cmd == "/tabs":
            if args and args[0].isdigit():
                idx = int(args[0])
                await self.session.switch_tab(idx)
                self.state.last_url = self._current_url() or self.state.last_url
                save_chat(self.state)
            tabs = await self.session.list_tabs()
            table = Table(
                title=f"[bold {YELLOW}]Open Tabs[/]",
                box=box.ROUNDED,
                border_style=PURPLE,
            )
            table.add_column("Index", style=f"bold {CYAN}", width=6)
            table.add_column("Active", width=7)
            table.add_column("Title")
            table.add_column("URL", style=CYAN)
            for tab in tabs:
                table.add_row(
                    str(tab["index"]),
                    f"[{GREEN}]✔[/]" if tab.get("active") else "",
                    str(tab.get("title", ""))[:40],
                    str(tab.get("url", "")),
                )
            self.console.print(table)
            return True

        if cmd == "/back":
            try:
                await self.session.page.go_back(wait_until="domcontentloaded")
            except Exception as exc:
                self.console.print(f"[{ORANGE}]Could not go back: {exc}[/]")
                return True
            cur = self._current_url() or self.session.page.url
            self.state.last_url = cur
            save_chat(self.state)
            self.console.print(f"[{GREEN}]↩ Navigated back to:[/] {cur}")
            return True

        if cmd == "/undo-note":
            if not self.state.turns:
                self.console.print(f"[{YELLOW}]No previous turn to mark as undone.[/]")
                return True
            self.state.turns[-1].undo_noted = True
            save_chat(self.state)
            self.console.print(
                f"[{YELLOW}]Noted undo on Turn {self.state.turns[-1].turn}. "
                "Follow-up turns will treat that turn as reverted.[/]"
            )
            return True

        if cmd == "/plan":
            if args:
                task_text = " ".join(args)
                plan = await create_plan(
                    task_text,
                    url=self._current_url() or None,
                    provider=self.provider,
                    hints=build_chat_hints(self.state, self._current_url()),
                )
                subgoals = plan.subgoals
            elif self.state.turns and self.state.turns[-1].plan:
                subgoals = self.state.turns[-1].plan
            else:
                self.console.print(
                    f"[{YELLOW}]No plan recorded yet. Use /plan <task> to preview one.[/]"
                )
                return True
            body = "\n".join(f"[bold {CYAN}]{i}.[/] {g}" for i, g in enumerate(subgoals, 1))
            self.console.print(
                Panel(
                    body,
                    title=f"[bold {YELLOW}]⚡ Chat Plan[/]",
                    border_style=PURPLE,
                )
            )
            return True

        if cmd == "/save":
            if not args:
                self.console.print(f"[{YELLOW}]Usage:[/] /save <recipe-name>")
                return True
            try:
                out_path = save_chat_as_recipe(self.state, args[0])
                self.console.print(
                    f"[{GREEN}]✔ Saved replayable YAML recipe:[/] {out_path}"
                )
            except Exception as exc:
                self.console.print(f"[{RED}]✘ Failed to save recipe:[/] {exc}")
            return True

        if cmd == "/new-tab":
            target = args[0] if args else None
            if target and not self._check_url_safety(target, action_label="new_tab"):
                return True
            page = await self.session.new_tab(target)
            cur = page.url if page.url != "about:blank" else (target or "")
            if cur:
                self.state.last_url = cur
                save_chat(self.state)
            self.console.print(f"[{GREEN}]Opened new tab[/] {cur or '(blank)'}")
            return True

        if cmd == "/close":
            await self.session.close_tab()
            cur = self._current_url()
            self.state.last_url = cur or self.state.last_url
            save_chat(self.state)
            self.console.print(f"[{CYAN}]Closed tab. Active URL: {cur or 'about:blank'}[/]")
            return True

        if cmd == "/letter":
            from spark_cli.docs.letters.google_docs import GoogleDocLetterRecipe
            from spark_cli.recipes.runner import run_recipe

            use_local = "--local" in args
            use_yes = "--yes" in args or "-y" in args
            req_tokens = [a for a in args if a not in ("--local", "--yes", "-y")]
            req_text = " ".join(req_tokens).strip()
            if not req_text:
                self.console.print(f"[{YELLOW}]Usage:[/] /letter \"<request>\" [--local] [--yes]")
                return True
            recipe = GoogleDocLetterRecipe()
            res = await run_recipe(
                recipe,
                {"request": req_text, "local": use_local, "yes": use_yes},
                session=None if use_local else self.session,
                provider=self.provider,
                config=self.config,
                ui=self.console,
                headless=self.session.headless,
                yolo=self.yolo,
                profile=self.state.profile,
                no_dashboard=self.no_dashboard,
            )
            icon = f"[{GREEN}]✔[/]" if res.success else f"[{RED}]✘[/]"
            self.console.print(f"{icon} {res.message}")
            return True

        if cmd == "/where":
            from spark_cli.index.query import check_index_health, render_file_results, search
            from spark_cli.index.store import IndexStore

            query_str = " ".join(args).strip()
            if not query_str:
                self.console.print(f"[{YELLOW}]Usage:[/] /where <description>")
                return True
            with IndexStore() as store:
                health = check_index_health(store)
                hits = search(query_str, store=store, provider=self.provider, rerank=False)
            render_file_results(
                hits,
                title=f"⚡ Where: {query_str}",
                console=self.console,
                health_warning=health,
                show_snippet=True,
                prompt_open=False,
            )
            return True

        self.console.print(
            f"[{YELLOW}]Unknown command '{tokens[0]}'.[/] Type [{CYAN}]/help[/] for chat commands."
        )
        return True

    async def handle_user_turn(self, message: str) -> ChatTurn:
        """Execute a single chat turn against the persistent browser session."""
        clean_user = sanitize_chat_text(message.strip())
        if is_stop_requested():
            raise RuntimeError("STOP file present (~/.spark/STOP). Aborting turn.")

        explicit_url = _extract_explicit_url(message)
        if explicit_url and not self._check_url_safety(explicit_url, action_label="goto"):
            turn = ChatTurn(
                turn=len(self.state.turns) + 1,
                user=clean_user,
                assistant=f"Blocked navigation to {explicit_url} by safety policy.",
                url=self._current_url(),
                success=False,
                steps=0,
            )
            self.state.turns.append(turn)
            compact_chat_history(self.state)
            save_chat(self.state)
            return turn

        current_url = self._current_url()
        hints = build_chat_hints(self.state, current_url)

        recipe_result = None
        if not self.no_recipe:
            matched, _score = match_recipe(message, config=self.config, provider=self.provider)
            if matched is not None:
                recipe_url = explicit_url or (
                    current_url if matched.name == "page-summarizer" and current_url else None
                )
                recipe_result = await try_route_and_run_recipe(
                    message,
                    recipe_url,
                    session=self.session,
                    provider=self.provider,
                    config=self.config,
                    console=self.console,
                    headless=self.session.headless,
                    yolo=self.yolo,
                    yes=True,
                    profile=self.state.profile,
                    no_dashboard=self.no_dashboard,
                )

        if recipe_result is not None and not (recipe_result.outputs or {}).get("cancelled"):
            new_url = self._current_url() or current_url
            turn = ChatTurn(
                turn=len(self.state.turns) + 1,
                user=clean_user,
                assistant=sanitize_chat_text(recipe_result.message),
                url=new_url,
                success=recipe_result.success,
                steps=recipe_result.steps_run,
                run_id=recipe_result.run_id,
                plan=[f"Recipe: {recipe_result.recipe_name}"],
            )
        else:
            res = await run_task(
                task=message,
                url=explicit_url,
                session=self.session,
                provider=self.provider,
                config=self.config,
                ui=self.console,
                headless=self.session.headless,
                max_steps=self.max_steps,
                yolo=self.yolo,
                profile=self.state.profile,
                no_dashboard=self.no_dashboard,
                extra_hints=hints,
                skip_url_prompt=True,
            )
            plan_steps: list[str] = []
            action_notes: list[str] = []
            if res.run_id:
                try:
                    logged = load_run(res.run_id)
                    plan_steps = list(logged.get("task", {}).get("plan", []))
                    for st in logged.get("steps", []):
                        act = st.get("action") or {}
                        act_name = act.get("action")
                        if act_name:
                            action_notes.append(f"{act_name}: {st.get('result', {}).get('message', '')[:60]}")
                except Exception:
                    pass
            new_url = self._current_url() or (res.final_url or "")
            turn = ChatTurn(
                turn=len(self.state.turns) + 1,
                user=clean_user,
                assistant=sanitize_chat_text(res.result_text),
                url=new_url,
                success=res.success,
                steps=res.steps,
                run_id=res.run_id,
                plan=plan_steps,
                actions_summary=[sanitize_chat_text(x) for x in action_notes[-8:]],
            )

        self.state.turns.append(turn)
        if turn.url:
            self.state.last_url = turn.url
        compact_chat_history(self.state)
        save_chat(self.state)
        return turn

    async def run_loop(
        self,
        *,
        prompt_fn: Optional[Callable[[], str]] = None,
    ) -> ChatSessionState:
        """Run interactive chat prompt loop until /exit or Ctrl+D."""
        ensure_spark_home()
        if prompt_fn is None:
            if sys.stdin.isatty():
                pt = _create_chat_prompt_session(get_spark_home() / "chat_history.txt")

                def _prompt() -> str:
                    return pt.prompt()

                prompt_fn = _prompt
            else:
                def _stdin_prompt() -> str:
                    self.console.print("chat> ", end="")
                    raw = sys.stdin.readline()
                    if raw == "":
                        raise EOFError
                    return raw.rstrip("\r\n")

                prompt_fn = _stdin_prompt

        self.console.print(
            Panel(
                f"[bold {CYAN}]Chat ID:[/] {self.state.chat_id}  "
                f"[bold {CYAN}]Profile:[/] {self.state.profile}  "
                f"[bold {CYAN}]URL:[/] {self._current_url() or 'about:blank'}\n"
                f"[{DIM_GRAY}]Type instructions to continue on the open page, or /help for commands.[/]",
                title=f"[bold {YELLOW}]⚡ Spark Chat Session[/]",
                border_style=PURPLE,
            )
        )

        loop = asyncio.get_running_loop()

        while True:
            try:
                line = await asyncio.to_thread(prompt_fn)
            except KeyboardInterrupt:
                self.console.print("")
                continue
            except EOFError:
                save_chat(self.state)
                self.console.print(
                    f"[{CYAN}]Chat saved ({self.state.chat_id}). Goodbye! ⚡[/]"
                )
                break

            stripped = (line or "").strip()
            if not stripped:
                continue

            if stripped.startswith("/"):
                try:
                    keep_running = await self.handle_slash_command(stripped)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    self.console.print(f"[{YELLOW}]Command cancelled.[/]")
                    keep_running = True
                if not keep_running:
                    break
                continue

            async def _run_turn_cancellable() -> ChatTurn:
                try:
                    return await self.handle_user_turn(stripped)
                except KeyboardInterrupt as exc:
                    raise asyncio.CancelledError() from exc

            turn_task = asyncio.create_task(_run_turn_cancellable())

            def _cancel_turn(*_args: Any) -> None:
                if not turn_task.done():
                    loop.call_soon_threadsafe(turn_task.cancel)

            prev_sigint = None
            has_sigint = hasattr(signal, "SIGINT")
            try:
                if has_sigint:
                    try:
                        prev_sigint = signal.getsignal(signal.SIGINT)
                        signal.signal(signal.SIGINT, _cancel_turn)
                    except ValueError:
                        prev_sigint = None
                turn = await turn_task
                icon = f"[{GREEN}]✔[/]" if turn.success else f"[{RED}]✘[/]"
                self.console.print(
                    f"{icon} [bold]Turn {turn.turn}[/bold] ({turn.steps} steps): {turn.assistant}"
                )
            except (KeyboardInterrupt, asyncio.CancelledError):
                if not turn_task.done():
                    turn_task.cancel()
                    try:
                        await turn_task
                    except (KeyboardInterrupt, asyncio.CancelledError):
                        pass
                interrupted_turn = ChatTurn(
                    turn=len(self.state.turns) + 1,
                    user=sanitize_chat_text(stripped),
                    assistant="Turn cancelled by user (Ctrl+C). Browser session kept open.",
                    url=self._current_url(),
                    success=False,
                    steps=0,
                    interrupted=True,
                )
                self.state.turns.append(interrupted_turn)
                compact_chat_history(self.state)
                save_chat(self.state)
                self.console.print(
                    f"\n[{YELLOW}]Turn interrupted (Ctrl+C). Browser session remains open.[/]"
                )
            except Exception as exc:
                self.console.print(f"[{RED}]✘ Turn error:[/] {exc}")
            finally:
                if has_sigint and prev_sigint is not None:
                    try:
                        signal.signal(signal.SIGINT, prev_sigint)
                    except ValueError:
                        pass

        return self.state


async def run_chat_session(
    url: Optional[str] = None,
    *,
    resume_id: Optional[str] = None,
    profile: Optional[str] = None,
    headless: Optional[bool] = None,
    max_steps: int = 15,
    yolo: bool = False,
    no_dashboard: bool = True,
    no_recipe: bool = False,
    provider: Optional[BaseProvider] = None,
    config: Optional[SparkConfig] = None,
    console: Optional[Console] = None,
    session: Optional[BrowserSession] = None,
    prompt_fn: Optional[Callable[[], str]] = None,
) -> ChatSessionState:
    """Open or resume a persistent browser chat session."""
    cfg = config or load_config()
    out_console = console or create_console()
    active_provider = provider or get_provider(cfg)
    effective_headless = cfg.headless if headless is None else headless
    active_profile = profile or cfg.profile

    if resume_id:
        state = load_chat(resume_id)
        if profile:
            state.profile = profile
    else:
        state = create_chat_state(profile=active_profile, start_url=url)

    owns_session = session is None
    active_session = session or BrowserSession(
        profile=state.profile,
        headless=effective_headless,
        downloads_dir=cfg.downloads_dir,
        config=cfg,
    )

    runner = ChatRunner(
        state=state,
        session=active_session,
        provider=active_provider,
        config=cfg,
        console=out_console,
        max_steps=max_steps,
        yolo=yolo,
        no_dashboard=no_dashboard,
        no_recipe=no_recipe,
    )

    initial_url = url or (state.last_url if resume_id else None)
    try:
        if owns_session:
            await active_session.start()
        if initial_url and runner._check_url_safety(initial_url, action_label="goto"):
            landed = await active_session.goto(initial_url)
            state.last_url = landed
            save_chat(state)
        return await runner.run_loop(prompt_fn=prompt_fn)
    finally:
        save_chat(state)
        if owns_session:
            await active_session.close()

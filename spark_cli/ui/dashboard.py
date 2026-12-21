"""Rich Live terminal dashboard for Spark CLI agent execution (Stage 6)."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
import threading
import time
from typing import TYPE_CHECKING, Any, Iterator, Literal, Optional, Sequence

from rich import box
from rich.console import Console, RenderableType
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from spark_cli.ui.anim import AnimFrame, RunningAnimator

if TYPE_CHECKING:
    from spark_cli.agent.planner import Plan
from spark_cli.ui.theme import (
    CYAN,
    DIM_GRAY,
    GREEN,
    ORANGE,
    PURPLE,
    RED,
    TITLE_GRADIENT,
    YELLOW,
    create_console,
    gradient_text,
    is_no_color,
)

StatusState = Literal["running", "waiting", "error", "done"]

_SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
_ACTIVE_DASHBOARDS_LOCK = threading.Lock()
_ACTIVE_DASHBOARDS: list["SparkDashboard"] = []


@contextmanager
def paused_active_dashboard() -> Iterator[None]:
    """Pause any active Rich Live dashboard while interactive terminal prompts run."""
    with _ACTIVE_DASHBOARDS_LOCK:
        active = list(_ACTIVE_DASHBOARDS)
    paused_here: list[SparkDashboard] = []
    for dash in active:
        if dash.use_live and dash._live is not None and not dash._paused:
            dash.pause()
            paused_here.append(dash)
    try:
        yield
    finally:
        for dash in reversed(paused_here):
            dash.resume()


@dataclass
class DashboardStep:
    """Single action step rendered inside the dashboard ACTIONS pane."""

    step_num: int
    desc: str
    status: Literal["running", "ok", "fail", "noop", "blocked", "refused"] = "running"
    duration_s: float = 0.0


@dataclass
class _EmptyPlan:
    subgoals: list[str] = field(default_factory=list)
    completed: set[int] = field(default_factory=set)
    current_index: int = 0
    start_url: str = ""


@dataclass
class DashboardState:
    """Mutable state rendered into the live dashboard."""

    task: str
    max_steps: int
    model: str
    safety_mode: str = "normal"
    start_url: str = ""
    current_url: str = ""
    plan: Any = field(default_factory=_EmptyPlan)
    steps: list[DashboardStep] = field(default_factory=list)
    active_step: Optional[DashboardStep] = None
    thought: str = ""
    tokens_used: int = 0
    total_step_time: float = 0.0
    completed_steps: int = 0
    current_step_num: int = 0
    status: StatusState = "running"
    waiting_reason: Optional[str] = None
    injection_warning: Optional[str] = None
    notice: Optional[str] = None
    queue: Optional[dict[str, Any]] = None
    started_at: float = field(default_factory=time.monotonic)
    spinner_idx: int = 0


def _truncate(text: str, limit: int) -> str:
    """Truncate text cleanly with an ellipsis when exceeding limit."""
    clean = " ".join((text or "").split())
    if len(clean) <= limit:
        return clean
    if limit <= 3:
        return clean[:limit]
    return clean[: limit - 3] + "..."


class SparkDashboard:
    """Rich Live TUI dashboard when stdout is a TTY, with plain fallback otherwise."""

    def __init__(
        self,
        task: str,
        max_steps: int,
        model: str,
        safety_mode: str = "normal",
        console: Optional[Console] = None,
        no_dashboard: bool = False,
        animation: Optional[bool] = None,
    ) -> None:
        self.console = console or create_console()
        self.use_live: bool = bool(self.console.is_terminal and not no_dashboard)
        if animation is None:
            try:
                from spark_cli.config import load_config

                anim_cfg = bool(getattr(load_config(), "animation", True))
            except Exception:
                anim_cfg = True
        else:
            anim_cfg = bool(animation)
        self._animate: bool = bool(anim_cfg and self.use_live and not is_no_color())
        self.state = DashboardState(
            task=task,
            max_steps=max_steps,
            model=model,
            safety_mode=safety_mode,
        )
        self._live: Optional[Live] = None
        self._paused: bool = False
        self._animator = RunningAnimator(enabled=self._animate, fps=6.0, on_tick=self.refresh)

    def _sync_animator(self) -> None:
        st = self.state.status
        if st == "running":
            self._animator.set_state("running")
            if self._live is not None and not self._paused:
                self._animator.start()
        elif st == "waiting":
            self._animator.set_state("waiting")
        elif st == "done":
            self._animator.set_state("done")
        else:
            self._animator.set_state("error")

    def start(self) -> None:
        """Start the Rich Live display if running interactively in a TTY."""
        if not self.use_live or self._live is not None:
            return
        self._live = Live(
            self.render(),
            console=self.console,
            refresh_per_second=6,
            transient=False,
            screen=False,
        )
        self._live.start()
        self._paused = False
        with _ACTIVE_DASHBOARDS_LOCK:
            if self not in _ACTIVE_DASHBOARDS:
                _ACTIVE_DASHBOARDS.append(self)
        self._sync_animator()

    def stop(self) -> None:
        """Stop the Rich Live display and background animation timer cleanly."""
        with _ACTIVE_DASHBOARDS_LOCK:
            if self in _ACTIVE_DASHBOARDS:
                _ACTIVE_DASHBOARDS.remove(self)
        self._animator.stop()
        if self._live is not None:
            try:
                self._live.stop()
            except Exception:
                pass
            self._live = None
        self._paused = False

    def pause(self) -> None:
        """Temporarily stop Rich Live and animation timer so confirmation prompts never conflict."""
        self._animator.stop()
        if self._live is not None and not self._paused:
            try:
                self._live.stop()
            except Exception:
                pass
            self._paused = True

    def resume(self) -> None:
        """Resume Rich Live after interactive terminal prompts finish."""
        if not self.use_live or not self._paused:
            return
        if self._live is not None:
            try:
                self._live.start(refresh=True)
                self._paused = False
                self._sync_animator()
                self.refresh()
                return
            except Exception:
                pass
        self._live = Live(
            self.render(),
            console=self.console,
            refresh_per_second=6,
            transient=False,
            screen=False,
        )
        self._live.start()
        self._paused = False
        self._sync_animator()

    def refresh(self) -> None:
        """Advance spinner and push an updated render frame to Live."""
        self.state.spinner_idx = (self.state.spinner_idx + 1) % len(_SPINNER_FRAMES)
        if self._live is not None and not self._paused:
            try:
                self._live.update(self.render(), refresh=True)
            except Exception:
                pass

    def set_plan(self, plan: "Plan") -> None:
        """Update displayed sub-goal plan."""
        self.state.plan = plan
        if plan.start_url and not self.state.current_url:
            self.state.current_url = plan.start_url
        self.refresh()

    def set_url(self, url: Optional[str]) -> None:
        """Update active URL shown in bottom stats bar."""
        if url:
            self.state.current_url = url
        self.refresh()

    def set_waiting(self, reason: Optional[str]) -> None:
        """Enter or exit waiting-for-human state with a prominent yellow box."""
        self.state.waiting_reason = reason
        self.state.status = "waiting" if reason else "running"
        self._sync_animator()
        self.refresh()

    def set_injection_warning(self, message: Optional[str]) -> None:
        """Display a prompt-injection warning banner inside the dashboard."""
        self.state.injection_warning = message
        self.refresh()

    def set_notice(self, message: Optional[str]) -> None:
        """Record a brief single-line policy/domain notice."""
        self.state.notice = message
        self.refresh()

    def set_queue_state(
        self,
        *,
        summary: str,
        done: int,
        failed: int,
        pending: int,
        total: int,
        eta: str = "--:--",
        jobs: Sequence[dict[str, Any]] = (),
    ) -> None:
        """Update live job queue progress table rendered inside the dashboard."""
        self.state.queue = {
            "summary": summary,
            "done": done,
            "failed": failed,
            "pending": pending,
            "total": total,
            "eta": eta,
            "jobs": list(jobs),
        }
        self.refresh()

    def begin_step(self, step_num: int, desc: str = "Thinking...") -> None:
        """Mark a step as currently running."""
        self.state.current_step_num = step_num
        self.state.status = "running"
        self._sync_animator()
        self.state.active_step = DashboardStep(step_num=step_num, desc=desc, status="running")
        self.refresh()

    def add_tokens(self, tokens: int) -> None:
        """Accumulate estimated tokens used."""
        self.state.tokens_used += max(0, tokens)
        self.refresh()

    def set_thought(self, thought: Optional[str]) -> None:
        """Update short model thought line."""
        if thought:
            self.state.thought = thought.strip()
            self.refresh()

    def finish_step(
        self,
        step_num: int,
        desc: str,
        status: Literal["ok", "fail", "noop", "blocked", "refused"],
        duration_s: float,
    ) -> None:
        """Record a completed step in history and update timing stats."""
        self.state.active_step = None
        self.state.current_step_num = step_num
        self.state.completed_steps += 1
        self.state.total_step_time += max(0.0, duration_s)
        if status in ("fail", "blocked"):
            self.state.status = "error"
        else:
            self.state.status = "running"
        self._sync_animator()
        self.state.steps.append(
            DashboardStep(
                step_num=step_num,
                desc=desc,
                status=status,
                duration_s=duration_s,
            )
        )
        if len(self.state.steps) > 40:
            self.state.steps = self.state.steps[-40:]
        self.refresh()

    def _build_header(self, width: int) -> RenderableType:
        """Build 1-line Spark header with pulsing ⚡/state badge, spinner, task, and elapsed clock."""
        no_color = is_no_color()
        elapsed = max(0.0, time.monotonic() - self.state.started_at)
        elapsed_i = int(elapsed)
        mins, secs = divmod(elapsed_i, 60)
        elapsed_str = f"{mins:02d}:{secs:02d}"

        anim_state = self.state.status
        self._animator.set_state(
            "running" if anim_state == "running" else (
                "waiting" if anim_state == "waiting" else ("done" if anim_state == "done" else "error")
            )
        )
        frame: AnimFrame = self._animator.frame(elapsed_s=elapsed)

        header = Text()
        sym_style = None if no_color else (f"bold {frame.color}" if frame.color else f"bold {YELLOW}")
        header.append(frame.symbol, style=sym_style)
        header.append(" ")
        header.append_text(
            Text("SPARK", style="bold")
            if no_color
            else gradient_text("SPARK", TITLE_GRADIENT, bold=True)
        )

        status_txt = f"{frame.spinner} {frame.label}".strip() if frame.spinner else frame.label
        header.append("  |  ", style=None if no_color else DIM_GRAY)
        header.append(status_txt, style=sym_style if not no_color else None)

        task_budget = max(10, width - 52)
        task_str = _truncate(self.state.task, task_budget)
        header.append("  |  ", style=None if no_color else DIM_GRAY)
        header.append(task_str, style="bold" if not no_color else None)
        header.append("  |  ", style=None if no_color else DIM_GRAY)
        header.append(elapsed_str, style=None if no_color else YELLOW)
        return Panel(
            header,
            box=box.ROUNDED,
            border_style="none" if no_color else PURPLE,
            padding=(0, 1),
        )

    def _build_plan_panel(self) -> Panel:
        """Render the left-column PLAN panel with green ✔, yellow ▶, dim ○."""
        no_color = is_no_color()
        plan = self.state.plan
        lines: list[str] = []
        if not plan.subgoals:
            lines.append("[dim]Planning...[/dim]" if not no_color else "Planning...")
        else:
            for idx, goal in enumerate(plan.subgoals):
                if idx in plan.completed:
                    badge = f"[{GREEN}]✔[/]" if not no_color else "✔"
                    lines.append(f"{badge} {goal}")
                elif idx == plan.current_index:
                    badge = f"[bold {YELLOW}]▶[/]" if not no_color else "▶"
                    lines.append(f"{badge} [bold]{goal}[/bold]" if not no_color else f"{badge} {goal}")
                else:
                    badge = f"[{DIM_GRAY}]○[/]" if not no_color else "○"
                    txt = f"[{DIM_GRAY}]{goal}[/]" if not no_color else goal
                    lines.append(f"{badge} {txt}")

        if self.state.injection_warning:
            warn_prefix = f"[bold {RED}]⚠ INJECTION DEFENCE:[/]" if not no_color else "⚠ INJECTION:"
            lines.append("")
            lines.append(f"{warn_prefix} {_truncate(self.state.injection_warning, 80)}")
        elif self.state.notice:
            note_prefix = f"[{YELLOW}]ℹ[/]" if not no_color else "ℹ"
            lines.append("")
            lines.append(f"{note_prefix} {_truncate(self.state.notice, 80)}")

        title = f"[bold {CYAN}]PLAN[/]" if not no_color else "PLAN"
        return Panel(
            "\n".join(lines),
            title=title,
            box=box.ROUNDED,
            border_style="none" if no_color else PURPLE,
            padding=(0, 1),
        )

    def _build_actions_panel(self, width: int) -> Panel:
        """Render the right-column ACTIONS panel with last 8 steps and THINKING line."""
        no_color = is_no_color()
        recent = list(self.state.steps[-8:])
        if self.state.active_step is not None:
            # Keep active step at bottom within 8 visible lines
            recent = (recent + [self.state.active_step])[-8:]

        rows: list[str] = []
        desc_limit = max(20, width - 28)
        for st in recent:
            if st.status == "running":
                spinner = _SPINNER_FRAMES[self.state.spinner_idx % len(_SPINNER_FRAMES)]
                mark = f"[{YELLOW}]{spinner}[/]" if not no_color else spinner
                suffix = f"[{CYAN}]...[/]" if not no_color else "..."
            elif st.status == "ok":
                mark = f"[{CYAN}]▶[/]" if not no_color else "▶"
                suffix = (f"[{GREEN}]✔[/] {st.duration_s:.1f}s" if not no_color else f"✔ {st.duration_s:.1f}s")
            elif st.status == "noop":
                mark = f"[{YELLOW}]▶[/]" if not no_color else "▶"
                suffix = (f"[{YELLOW}]↷ no-op[/] {st.duration_s:.1f}s" if not no_color else f"↷ {st.duration_s:.1f}s")
            elif st.status == "refused":
                mark = f"[{YELLOW}]▶[/]" if not no_color else "▶"
                suffix = (f"[{YELLOW}]✘ refused[/] {st.duration_s:.1f}s" if not no_color else f"✘ refused {st.duration_s:.1f}s")
            else:
                mark = f"[{RED}]▶[/]" if not no_color else "▶"
                suffix = (f"[{RED}]✘[/] {st.duration_s:.1f}s" if not no_color else f"✘ {st.duration_s:.1f}s")
            rows.append(f"#{st.step_num} {mark} {_truncate(st.desc, desc_limit)} {suffix}")

        if not rows:
            rows.append("[dim]Waiting for first action...[/dim]" if not no_color else "Waiting for first action...")

        thought_text = _truncate(self.state.thought or "—", max(20, width - 16))
        rows.append("")
        if no_color:
            rows.append(f"THINKING: {thought_text}")
        else:
            rows.append(f"[bold {ORANGE}]THINKING:[/] [{DIM_GRAY}]{thought_text}[/]")

        content: RenderableType = "\n".join(rows)
        if self.state.waiting_reason:
            wait_panel = Panel(
                f"WAITING FOR YOU: {self.state.waiting_reason}. Finish in the browser, then press Enter.",
                border_style="none" if no_color else YELLOW,
                padding=(0, 1),
            )
            tbl = Table.grid(expand=True)
            tbl.add_row(content)
            tbl.add_row(wait_panel)
            content = tbl

        title = f"[bold {CYAN}]ACTIONS[/]" if not no_color else "ACTIONS"
        return Panel(
            content,
            title=title,
            box=box.ROUNDED,
            border_style="none" if no_color else PURPLE,
            padding=(0, 1),
        )

    def _build_queue_panel(self) -> Panel:
        """Render live queue table showing active item, done/failed counts, and ETA."""
        no_color = is_no_color()
        q = self.state.queue or {}
        summary = str(q.get("summary") or "Queue idle")
        done_cnt = int(q.get("done") or 0)
        failed_cnt = int(q.get("failed") or 0)
        pending_cnt = int(q.get("pending") or 0)
        eta = str(q.get("eta") or "--:--")
        jobs = list(q.get("jobs") or [])

        table = Table(
            box=box.SIMPLE_HEAD,
            border_style="none" if no_color else PURPLE,
            header_style=("bold" if no_color else f"bold {YELLOW}"),
            padding=(0, 1),
            expand=True,
        )
        table.add_column("#", justify="right", width=4)
        table.add_column("Item", style=None if no_color else CYAN)
        table.add_column("State", width=12)
        table.add_column("Time", justify="right", width=7)

        # Keep visible rows centered around active/recent jobs (max 6)
        visible_jobs = jobs[:6]
        active_indices = [i for i, j in enumerate(jobs) if j.get("status") == "running"]
        if active_indices:
            start_i = max(0, active_indices[0] - 2)
            visible_jobs = jobs[start_i : start_i + 6]

        for j in visible_jobs:
            st = str(j.get("status") or "pending")
            if st == "done":
                badge = "✔ done" if no_color else f"[{GREEN}]✔ done[/]"
            elif st == "running":
                badge = "▶ running" if no_color else f"[bold {YELLOW}]▶ running[/]"
            elif st == "failed":
                badge = "✘ failed" if no_color else f"[{RED}]✘ failed[/]"
            elif st == "skipped":
                badge = "↷ skipped" if no_color else f"[{DIM_GRAY}]↷ skipped[/]"
            else:
                badge = "○ pending" if no_color else f"[{DIM_GRAY}]○ pending[/]"
            dur = float(j.get("duration_s") or 0.0)
            dur_str = f"{dur:.1f}s" if dur > 0 else "—"
            table.add_row(str(j.get("index", "")), _truncate(str(j.get("title") or j.get("id") or ""), 36), badge, dur_str)

        stats_line = (
            f"{summary}   |   done: {done_cnt}  failed: {failed_cnt}  pending: {pending_cnt}  ETA: {eta}"
        )
        grid = Table.grid(expand=True)
        grid.add_row(Text(stats_line, style="bold" if no_color else f"bold {YELLOW}"))
        if visible_jobs:
            grid.add_row(table)

        title = "QUEUE" if no_color else f"[bold {CYAN}]QUEUE[/]"
        return Panel(
            grid,
            title=title,
            box=box.ROUNDED,
            border_style="none" if no_color else PURPLE,
            padding=(0, 1),
        )

    def _build_footer(self, width: int) -> Panel:
        """Render the bottom stats bar with step counter, tokens, avg timing, URL, and dot."""
        no_color = is_no_color()
        avg_s = (
            self.state.total_step_time / self.state.completed_steps
            if self.state.completed_steps > 0
            else 0.0
        )
        dot_color = {
            "running": GREEN,
            "waiting": YELLOW,
            "error": RED,
            "done": GREEN,
        }.get(self.state.status, GREEN)
        dot = f"[{dot_color}]●[/]" if not no_color else "●"

        url_budget = max(16, min(42, width // 4))
        url_str = _truncate(self.state.current_url or "(no page)", url_budget)
        bar = (
            f"{dot} step {self.state.current_step_num}/{self.state.max_steps}  "
            f"tokens ~{self.state.tokens_used}  "
            f"avg {avg_s:.1f}s/step  "
            f"model {self.state.model}  "
            f"safety {self.state.safety_mode}  "
            f"url {url_str}"
        )
        return Panel(
            bar,
            box=box.ROUNDED,
            border_style="none" if no_color else PURPLE,
            padding=(0, 1),
        )

    def render(self, width: Optional[int] = None) -> Layout:
        """Build the responsive Rich Layout for the current dashboard state."""
        term_width = width or self.console.width or 100
        compact = term_width < 100
        footer_size = 4 if term_width <= 120 else 3

        root = Layout(name="root")
        header = self._build_header(term_width)
        plan_panel = self._build_plan_panel()
        actions_panel = self._build_actions_panel(
            term_width if compact else max(40, int(term_width * 0.6))
        )
        footer = self._build_footer(term_width)

        if compact:
            if self.state.queue is not None:
                root.split_column(
                    Layout(header, name="header", size=3),
                    Layout(self._build_queue_panel(), name="queue"),
                    Layout(actions_panel, name="actions"),
                    Layout(footer, name="footer", size=footer_size),
                )
            else:
                root.split_column(
                    Layout(header, name="header", size=3),
                    Layout(plan_panel, name="plan"),
                    Layout(actions_panel, name="actions"),
                    Layout(footer, name="footer", size=footer_size),
                )
        else:
            body = Layout(name="body")
            if self.state.queue is not None:
                body.split_row(
                    Layout(self._build_queue_panel(), name="queue", ratio=2),
                    Layout(actions_panel, name="actions", ratio=3),
                )
            else:
                body.split_row(
                    Layout(plan_panel, name="plan", ratio=2),
                    Layout(actions_panel, name="actions", ratio=3),
                )
            root.split_column(
                Layout(header, name="header", size=3),
                body,
                Layout(footer, name="footer", size=footer_size),
            )
        return root

    def render_final_panel(
        self,
        *,
        success: bool,
        result_text: str,
        steps: int,
        duration_s: float,
        final_url: Optional[str] = None,
        files: Sequence[str] = (),
        run_id: str = "",
        run_dir: Optional[str] = None,
    ) -> Panel:
        """Build the final run summary panel (green on success, red on failure)."""
        self.state.status = "done" if success else "error"
        self._animator.stop()
        no_color = is_no_color()
        border = "none" if no_color else (GREEN if success else RED)
        status_line = (
            ("✔ Success" if success else "✘ Failed")
            if no_color
            else (
                f"[bold {GREEN}]✔ Success[/]"
                if success
                else f"[bold {RED}]✘ Failed[/]"
            )
        )
        lines = [
            f"[bold]Status:[/bold] {status_line}" if not no_color else f"Status: {status_line}",
            f"[bold]Result:[/bold] {result_text}" if not no_color else f"Result: {result_text}",
            (
                f"[bold]Steps:[/bold] {steps}   [bold]Duration:[/bold] {duration_s:.1f}s"
                if not no_color
                else f"Steps: {steps}   Duration: {duration_s:.1f}s"
            ),
        ]
        if final_url:
            lines.append(
                f"[bold]Final URL:[/bold] [{CYAN}]{final_url}[/]"
                if not no_color
                else f"Final URL: {final_url}"
            )
        if files:
            lines.append(
                "[bold]Files:[/bold] " + ", ".join(files)
                if not no_color
                else "Files: " + ", ".join(files)
            )
        if run_id:
            lines.append(f"[bold]Run ID:[/bold] {run_id}" if not no_color else f"Run ID: {run_id}")
        if run_dir:
            lines.append(
                f"[{DIM_GRAY}]Run folder: {run_dir}[/]"
                if not no_color
                else f"Run folder: {run_dir}"
            )

        title = (
            "⚡ Spark Run Summary"
            if no_color
            else (f"[bold {GREEN}]⚡ Spark Run Summary[/]" if success else f"[bold {RED}]⚡ Spark Run Summary[/]")
        )
        return Panel(
            "\n".join(lines),
            title=title,
            box=box.ROUNDED,
            border_style=border,
            padding=(0, 2),
        )

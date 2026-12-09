"""Shared single-thread 6-fps running indicator animation for welcome, dashboard, and toolbar."""

from __future__ import annotations

from dataclasses import dataclass
import threading
import time
from typing import Callable, Literal, Optional

from spark_cli.ui.theme import GREEN, RED, YELLOW, is_no_color

AnimState = Literal["idle", "running", "waiting", "done", "error"]

PULSE_COLORS: tuple[str, ...] = ("#FFD500", "#FFFFFF", "#FF8A00", "#FFD500")
SPINNER_FRAMES: tuple[str, ...] = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
DEFAULT_FPS: float = 6.0


@dataclass(frozen=True)
class AnimFrame:
    """Immutable snapshot of the current animation frame."""

    symbol: str
    color: Optional[str]
    spinner: str
    label: str
    state: AnimState


def render_static_frame(state: AnimState, elapsed_s: float = 0.0, *, frame_idx: int = 0) -> AnimFrame:
    """Compute one indicator frame deterministically without spawning threads."""
    if state == "running":
        color = None if is_no_color() else PULSE_COLORS[frame_idx % len(PULSE_COLORS)]
        spinner = SPINNER_FRAMES[frame_idx % len(SPINNER_FRAMES)]
        return AnimFrame(
            symbol="⚡",
            color=color,
            spinner=spinner,
            label=f"Working... {int(max(0.0, elapsed_s))}s",
            state="running",
        )
    if state == "waiting":
        return AnimFrame(
            symbol="⚡",
            color=None if is_no_color() else YELLOW,
            spinner="",
            label="Waiting for you",
            state="waiting",
        )
    if state == "done":
        return AnimFrame(
            symbol="✔",
            color=None if is_no_color() else GREEN,
            spinner="",
            label="Done",
            state="done",
        )
    if state == "error":
        return AnimFrame(
            symbol="✘",
            color=None if is_no_color() else RED,
            spinner="",
            label="Failed",
            state="error",
        )
    return AnimFrame(
        symbol="⚡",
        color=None if is_no_color() else YELLOW,
        spinner="",
        label="",
        state="idle",
    )


class RunningAnimator:
    """Single daemon-timer animator pulsing at 6 fps while state is ``running``.

    Adds near-zero CPU overhead, never runs when ``enabled=False`` or ``NO_COLOR`` is set,
    and stops cleanly on ``stop()`` or terminal states.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        fps: float = DEFAULT_FPS,
        on_tick: Optional[Callable[[], None]] = None,
    ) -> None:
        self.enabled: bool = bool(enabled) and not is_no_color()
        self.interval_s: float = 1.0 / max(1.0, fps)
        self.on_tick = on_tick

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state: AnimState = "idle"
        self._started_at: float = time.monotonic()
        self._frame_idx: int = 0

    @property
    def is_running(self) -> bool:
        """Return True when the background timer thread is currently alive."""
        t = self._thread
        return bool(t is not None and t.is_alive())

    def set_state(self, state: AnimState, *, reset_timer: bool = False) -> None:
        """Update animation state cleanly; stops background ticks automatically when non-running."""
        with self._lock:
            if reset_timer or (state == "running" and self._state != "running"):
                self._started_at = time.monotonic()
            self._state = state
        if state != "running":
            self.stop()

    def frame(self, *, elapsed_s: Optional[float] = None) -> AnimFrame:
        """Return the current frame cleanly without blocking."""
        with self._lock:
            st = self._state
            idx = self._frame_idx if (self.enabled and st == "running") else 0
            el = elapsed_s if elapsed_s is not None else (time.monotonic() - self._started_at)
        return render_static_frame(st, elapsed_s=el, frame_idx=idx)

    def step_frame(self) -> AnimFrame:
        """Advance frame index deterministically (useful for unit tests and manual ticks)."""
        with self._lock:
            self._frame_idx = (self._frame_idx + 1) % 1000000
            st = self._state
            idx = self._frame_idx if self.enabled else 0
            el = time.monotonic() - self._started_at
        return render_static_frame(st, elapsed_s=el, frame_idx=idx)

    def start(self) -> None:
        """Start the single background timer thread if enabled and state is running."""
        if not self.enabled:
            return
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()

            def _loop() -> None:
                while not self._stop_event.wait(self.interval_s):
                    with self._lock:
                        if self._state != "running":
                            break
                        self._frame_idx = (self._frame_idx + 1) % 1000000
                    if self.on_tick is not None:
                        try:
                            self.on_tick()
                        except Exception:
                            pass

            self._thread = threading.Thread(target=_loop, daemon=True, name="spark-running-anim")
            self._thread.start()

    def stop(self) -> None:
        """Signal the timer thread to stop cleanly and wait briefly for exit."""
        self._stop_event.set()
        t = self._thread
        if t is not None and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=0.35)
        self._thread = None

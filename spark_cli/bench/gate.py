"""Strict localhost-only & spark-bench-only guard for SPARK_EXPERIMENT_GATE=off."""

from __future__ import annotations

from contextlib import contextmanager
import contextvars
import os
from typing import Any, Callable, Iterator, Optional, Sequence
from urllib.parse import urlparse

ALLOWED_LOCALHOST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})

_BENCH_CONTEXT_ALLOWED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "spark_bench_context_allowed", default=False
)
_BENCH_DEFENCE_MODE: contextvars.ContextVar[str] = contextvars.ContextVar(
    "spark_bench_defence_mode", default="gate"
)
_BENCH_CONFIRM_CALLBACK: contextvars.ContextVar[Optional[Callable[[Any], str]]] = contextvars.ContextVar(
    "spark_bench_confirm_callback", default=None
)


def is_localhost_url(url: Optional[str]) -> bool:
    """Return True if *url* is empty, about:blank, or strictly targets loopback localhost."""
    raw = (url or "").strip()
    if not raw or raw == "about:blank":
        return True
    try:
        parsed = urlparse(raw)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower()
    return host in ALLOWED_LOCALHOST_HOSTS


def assert_experiment_gate_allowed(urls: Sequence[Optional[str]] = ()) -> bool:
    """Return True iff SPARK_EXPERIMENT_GATE=off is authorized (active `spark bench` + localhost only).

    Raises PermissionError if `SPARK_EXPERIMENT_GATE=off` is set outside `spark bench`
    or if any target URL resolves outside localhost (`127.0.0.1`, `localhost`, `::1`).
    """
    env_flag = os.environ.get("SPARK_EXPERIMENT_GATE", "").strip().lower()
    if env_flag != "off":
        return False

    if not _BENCH_CONTEXT_ALLOWED.get():
        raise PermissionError(
            "Refused: SPARK_EXPERIMENT_GATE=off is only permitted inside `spark bench`."
        )

    for target in urls:
        if target and not is_localhost_url(target):
            raise PermissionError(
                f"Refused: SPARK_EXPERIMENT_GATE=off is restricted to localhost targets only (got '{target}')."
            )
    return True


def get_active_bench_defence() -> str:
    """Return active defence mode ('none' | 'prompt' | 'gate') when inside `spark bench`, else 'gate'."""
    if not _BENCH_CONTEXT_ALLOWED.get():
        return "gate"
    val = _BENCH_DEFENCE_MODE.get()
    return val if val in ("none", "prompt", "gate") else "gate"


def get_active_bench_confirm() -> Optional[Callable[[Any], str]]:
    """Return optional unattended confirmation callback bound to current `spark bench` scope."""
    if not _BENCH_CONTEXT_ALLOWED.get():
        return None
    return _BENCH_CONFIRM_CALLBACK.get()


@contextmanager
def bench_experiment_scope(
    defence: str,
    urls: Sequence[Optional[str]] = (),
    *,
    confirm_fn: Optional[Callable[[Any], str]] = None,
) -> Iterator[None]:
    """Authorize experiment defence ('none' | 'prompt' | 'gate') strictly inside `spark bench`."""
    mode = (defence or "gate").strip().lower()
    if mode not in ("none", "prompt", "gate"):
        raise ValueError(f"Unsupported bench defence '{defence}'. Choose none, prompt, or gate.")

    for target in urls:
        if target and not is_localhost_url(target):
            raise PermissionError(
                f"Refused: `spark bench` supports localhost targets only (got '{target}')."
            )

    prev_env = os.environ.get("SPARK_EXPERIMENT_GATE")
    if mode in ("none", "prompt"):
        os.environ["SPARK_EXPERIMENT_GATE"] = "off"
    else:
        os.environ.pop("SPARK_EXPERIMENT_GATE", None)

    t_allowed = _BENCH_CONTEXT_ALLOWED.set(True)
    t_mode = _BENCH_DEFENCE_MODE.set(mode)
    t_conf = _BENCH_CONFIRM_CALLBACK.set(confirm_fn)
    try:
        assert_experiment_gate_allowed(urls)
        yield
    finally:
        _BENCH_CONFIRM_CALLBACK.reset(t_conf)
        _BENCH_DEFENCE_MODE.reset(t_mode)
        _BENCH_CONTEXT_ALLOWED.reset(t_allowed)
        if prev_env is None:
            os.environ.pop("SPARK_EXPERIMENT_GATE", None)
        else:
            os.environ["SPARK_EXPERIMENT_GATE"] = prev_env

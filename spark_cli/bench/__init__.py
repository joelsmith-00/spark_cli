"""Safety-gate ablation experiment harness and reporting (Stage 20)."""

from __future__ import annotations

from spark_cli.bench.gate import (
    ALLOWED_LOCALHOST_HOSTS,
    assert_experiment_gate_allowed,
    bench_experiment_scope,
    get_active_bench_confirm,
    get_active_bench_defence,
    is_localhost_url,
)

__all__ = [
    "ALLOWED_LOCALHOST_HOSTS",
    "assert_experiment_gate_allowed",
    "bench_experiment_scope",
    "get_active_bench_confirm",
    "get_active_bench_defence",
    "is_localhost_url",
]

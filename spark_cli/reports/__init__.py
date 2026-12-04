"""Self-contained HTML report generators for Spark CLI runs and batches."""

from spark_cli.reports.html import (
    generate_batch_report,
    generate_run_report,
    get_reports_dir,
)

__all__ = [
    "generate_batch_report",
    "generate_run_report",
    "get_reports_dir",
]

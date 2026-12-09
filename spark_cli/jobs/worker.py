"""Detached background worker entrypoint (`python -m spark_cli.jobs.worker`)."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.jobs.manager import JobManager


async def _run_worker_main() -> None:
    mgr = JobManager()
    try:
        await mgr.wait_until_idle(timeout=None)
    finally:
        await mgr.shutdown()


def main() -> None:
    ensure_spark_home()
    pid_file: Path = get_spark_home() / "jobs" / "worker.pid"
    pid_file.parent.mkdir(parents=True, exist_ok=True)
    pid_file.write_text(str(os.getpid()), encoding="utf-8")
    try:
        asyncio.run(_run_worker_main())
    finally:
        pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()

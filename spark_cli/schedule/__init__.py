"""Cron-backed unattended task scheduler for Spark CLI."""

from spark_cli.schedule.scheduler import (
    ScheduleEntry,
    add_schedule,
    cron_matches,
    get_schedule,
    get_schedule_toml_path,
    install_cron_tick,
    is_schedule_due,
    load_schedules,
    next_run_after,
    pause_schedule,
    remove_schedule,
    resume_schedule,
    run_schedule_now,
    tick_schedules,
    uninstall_cron_tick,
    validate_cron,
)

__all__ = [
    "ScheduleEntry",
    "add_schedule",
    "cron_matches",
    "get_schedule",
    "get_schedule_toml_path",
    "install_cron_tick",
    "is_schedule_due",
    "load_schedules",
    "next_run_after",
    "pause_schedule",
    "remove_schedule",
    "resume_schedule",
    "run_schedule_now",
    "tick_schedules",
    "uninstall_cron_tick",
    "validate_cron",
]

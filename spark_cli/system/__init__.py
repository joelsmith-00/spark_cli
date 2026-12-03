"""Allowlist-guarded system application and path launchers (Stage 7.5D)."""

from spark_cli.system.apps import (
    DEFAULT_APPS,
    AppsPolicy,
    add_allowed_app,
    get_apps_toml_path,
    list_allowed_apps,
    load_apps_policy,
    open_app,
    open_path,
    remove_allowed_app,
    save_apps_policy,
)

__all__ = [
    "DEFAULT_APPS",
    "AppsPolicy",
    "add_allowed_app",
    "get_apps_toml_path",
    "list_allowed_apps",
    "load_apps_policy",
    "open_app",
    "open_path",
    "remove_allowed_app",
    "save_apps_policy",
]

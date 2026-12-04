"""Hash-approved local plugin loader and registry (~/.spark/plugins/)."""

from spark_cli.plugins.manager import (
    PluginActionSpec,
    PluginEntry,
    PluginSecurityError,
    PluginWrapperAction,
    compute_plugin_sha256,
    disable_plugin,
    discover_plugin_actions,
    discover_plugin_recipes,
    enable_plugin,
    get_plugins_dir,
    list_plugins,
    scaffold_plugin,
    validate_plugin_source,
)

__all__ = [
    "PluginActionSpec",
    "PluginEntry",
    "PluginSecurityError",
    "PluginWrapperAction",
    "compute_plugin_sha256",
    "disable_plugin",
    "discover_plugin_actions",
    "discover_plugin_recipes",
    "enable_plugin",
    "get_plugins_dir",
    "list_plugins",
    "scaffold_plugin",
    "validate_plugin_source",
]

"""SHA-256 hash-approved plugin manager under ~/.spark/plugins/."""

from __future__ import annotations

import ast
from datetime import datetime
import hashlib
import importlib.util
from pathlib import Path
import re
import sys
import tomllib
from typing import Any, Callable, Optional

from pydantic import BaseModel, Field
import tomli_w

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.recipes.base import Recipe
from spark_cli.safety.audit import log_audit_event
from spark_cli.safety.risk import Risk, RiskLevel, classify


class PluginSecurityError(RuntimeError):
    """Raised when a plugin violates Spark security or integrity checks."""


class PluginEntry(BaseModel):
    """Registry record for an approved plugin in ~/.spark/plugins/registry.toml."""

    name: str
    path: str
    enabled: bool = False
    sha256: str = ""
    description: str = ""
    updated_at: str = Field(
        default_factory=lambda: datetime.now().isoformat(timespec="seconds")
    )


class PluginActionSpec(BaseModel):
    """Declarative action exposed by an approved plugin."""

    name: str = Field(..., min_length=1)
    description: str = ""
    is_plugin_action: bool = True


class PluginWrapperAction(BaseModel):
    """Lightweight action object passed through ``spark_cli.safety.risk.classify``."""

    action: str
    params: dict[str, Any] = Field(default_factory=dict)
    is_plugin_action: bool = True


_FORBIDDEN_PLUGIN_IMPORTS = {
    "subprocess",
    "pty",
    "ctypes",
    "spark_cli.safety",
    "spark_cli.safety.risk",
    "spark_cli.safety.policy",
    "spark_cli.safety.paths",
    "spark_cli.safety.confirm",
}

_FORBIDDEN_CALL_NAMES = {
    "run_command",
    "shell",
    "bash",
    "system",
    "popen",
    "spawn",
    "execv",
    "execve",
}


def get_plugins_dir() -> Path:
    """Return ~/.spark/plugins/ and ensure it exists."""
    ensure_spark_home()
    pdir = get_spark_home() / "plugins"
    pdir.mkdir(parents=True, exist_ok=True)
    return pdir


def get_plugins_registry_path() -> Path:
    """Return path to ~/.spark/plugins/registry.toml."""
    return get_plugins_dir() / "registry.toml"


def _load_registry() -> dict[str, PluginEntry]:
    reg_path = get_plugins_registry_path()
    if not reg_path.exists():
        return {}
    try:
        with open(reg_path, "rb") as f:
            raw = tomllib.load(f)
        out: dict[str, PluginEntry] = {}
        for name, entry_raw in raw.get("plugins", {}).items():
            if isinstance(entry_raw, dict):
                out[name] = PluginEntry(name=name, **entry_raw)
        return out
    except Exception:
        return {}


def _save_registry(entries: dict[str, PluginEntry]) -> None:
    reg_path = get_plugins_registry_path()
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "plugins": {
            name: {
                "path": e.path,
                "enabled": e.enabled,
                "sha256": e.sha256,
                "description": e.description,
                "updated_at": e.updated_at,
            }
            for name, e in sorted(entries.items())
        }
    }
    reg_path.write_text(tomli_w.dumps(payload), encoding="utf-8")


def _safe_plugin_name(name: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]+", "_", (name or "").strip().lower()).strip("_")
    if not clean:
        raise ValueError("Plugin name must contain letters or digits.")
    return clean


def _resolve_plugin_file(name: str) -> Path:
    pdir = get_plugins_dir()
    clean = _safe_plugin_name(name)
    single = pdir / f"{clean}.py"
    if single.exists() and single.is_file():
        return single
    pkg = pdir / clean / "plugin.py"
    if pkg.exists() and pkg.is_file():
        return pkg
    raise FileNotFoundError(f"Plugin '{name}' not found in {pdir}.")


def compute_plugin_sha256(plugin_file: Path) -> str:
    """Compute SHA-256 hex digest for plugin Python file(s)."""
    h = hashlib.sha256()
    resolved = plugin_file.resolve()
    pdir = get_plugins_dir().resolve()
    # If part of a folder plugin (<plugins>/<name>/plugin.py), hash all .py files deterministically
    if resolved.parent != pdir and resolved.parent.parent == pdir:
        for py in sorted(resolved.parent.glob("**/*.py")):
            h.update(str(py.relative_to(resolved.parent)).encode("utf-8"))
            h.update(py.read_bytes())
    else:
        h.update(resolved.read_bytes())
    return h.hexdigest()


def validate_plugin_source(plugin_file: Path) -> None:
    """Static AST check refusing safety overrides and shell execution primitives."""
    src = plugin_file.read_text(encoding="utf-8")
    try:
        tree = ast.parse(src, filename=str(plugin_file))
    except SyntaxError as err:
        raise PluginSecurityError(f"Syntax error in plugin '{plugin_file.name}': {err}") from err

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                mod = alias.name
                if mod in _FORBIDDEN_PLUGIN_IMPORTS or mod.startswith("spark_cli.safety"):
                    raise PluginSecurityError(
                        f"Plugin '{plugin_file.name}' imports forbidden module '{mod}'."
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod in _FORBIDDEN_PLUGIN_IMPORTS or mod.startswith("spark_cli.safety"):
                raise PluginSecurityError(
                    f"Plugin '{plugin_file.name}' imports from forbidden module '{mod}'."
                )
        elif isinstance(node, ast.Call):
            fn = node.func
            fn_name = ""
            if isinstance(fn, ast.Name):
                fn_name = fn.id
            elif isinstance(fn, ast.Attribute):
                fn_name = fn.attr
            if fn_name in _FORBIDDEN_CALL_NAMES:
                raise PluginSecurityError(
                    f"Plugin '{plugin_file.name}' uses forbidden call '{fn_name}' (no shell tools allowed)."
                )


def _discover_plugin_files() -> dict[str, Path]:
    pdir = get_plugins_dir()
    found: dict[str, Path] = {}
    for py in sorted(pdir.glob("*.py")):
        if py.name.startswith("_"):
            continue
        found[py.stem.lower()] = py
    for sub in sorted(pdir.iterdir()):
        if sub.is_dir() and (sub / "plugin.py").exists():
            found[sub.name.lower()] = sub / "plugin.py"
    return found


def list_plugins() -> list[dict[str, Any]]:
    """List all discovered plugins in ~/.spark/plugins/ with approval & hash status."""
    files = _discover_plugin_files()
    registry = _load_registry()
    rows: list[dict[str, Any]] = []
    for name, path in files.items():
        actual_hash = compute_plugin_sha256(path)
        rec = registry.get(name)
        if rec is None:
            status = "disabled"
            stored_hash = ""
            enabled = False
        else:
            stored_hash = rec.sha256
            if rec.enabled and stored_hash != actual_hash:
                status = "tampered (auto-disabled)"
                enabled = False
            elif rec.enabled:
                status = "enabled"
                enabled = True
            else:
                status = "disabled"
                enabled = False
        rows.append(
            {
                "name": name,
                "path": str(path),
                "enabled": enabled,
                "status": status,
                "sha256": actual_hash,
                "stored_sha256": stored_hash,
                "description": rec.description if rec else "",
            }
        )
    return rows


def scaffold_plugin(name: str, *, description: str = "") -> Path:
    """Create a starter disabled plugin file in ~/.spark/plugins/<name>.py."""
    clean = _safe_plugin_name(name)
    out_path = get_plugins_dir() / f"{clean}.py"
    if out_path.exists():
        raise FileExistsError(f"Plugin '{clean}' already exists at {out_path}.")

    desc_txt = description.strip() or f"Sample Spark plugin ({clean})"
    template = f'''"""Spark CLI Plugin: {clean}.

Plugins are DISABLED by default and verified by SHA-256 hash on every load.
Enable with: spark plugins enable {clean}
"""

from __future__ import annotations

from typing import Any

from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult

PLUGIN_META = {{
    "name": "{clean}",
    "description": "{desc_txt}",
    "version": "0.1.0",
}}


class {clean.title().replace("_", "").replace("-", "")}Recipe(Recipe):
    """Starter custom recipe provided by plugin '{clean}'."""

    name = "{clean}-sample"
    description = "{desc_txt}"
    keywords = ["{clean} sample", "{clean}"]
    inputs = [
        RecipeInput(name="url", type="str", description="Target URL", default="https://example.com", required=False)
    ]

    def step_names(self, spec: dict[str, Any] | None = None) -> list[str]:
        return ["Open URL", "Read title"]

    async def generate(self, inputs: dict[str, Any], provider: Any) -> dict[str, Any]:
        return {{"url": inputs.get("url") or "https://example.com"}}

    async def execute(
        self,
        spec: dict[str, Any],
        session: Any,
        ui: Any,
        *,
        provider: Any = None,
        config: Any = None,
        context: dict[str, Any] | None = None,
    ) -> RecipeResult:
        target = str(spec.get("url") or "https://example.com")
        landed = await session.goto(target)
        info = await session.get_page_info()
        return RecipeResult(
            success=True,
            recipe_name=self.name,
            message=f"Plugin visited {{landed}} (title={{info.get('title', '')}})",
            steps_run=2,
            outputs={{"url": landed, "title": info.get("title", "")}},
        )


def get_recipes() -> list[Recipe]:
    """Return custom Recipe objects registered by this plugin."""
    return [{clean.title().replace("_", "").replace("-", "")}Recipe()]


def get_actions() -> dict[str, dict[str, Any]]:
    """Optional custom actions (classified via Spark risk engine, defaulting to CAUTION)."""
    return {{}}
'''
    out_path.write_text(template, encoding="utf-8")
    registry = _load_registry()
    registry[clean] = PluginEntry(
        name=clean,
        path=str(out_path),
        enabled=False,
        sha256=compute_plugin_sha256(out_path),
        description=desc_txt,
    )
    _save_registry(registry)
    return out_path


def _import_verified_plugin(name: str, path: Path) -> Any:
    """Import a hash-verified and AST-validated plugin module safely."""
    validate_plugin_source(path)
    mod_name = f"spark_plugin_{_safe_plugin_name(name)}"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for '{path}'.")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def enable_plugin(
    name: str,
    *,
    yes: bool = False,
    input_fn: Optional[Callable[[str], str]] = None,
) -> PluginEntry:
    """Inspect plugin safety, compute SHA-256 hash, confirm with user, and enable."""
    path = _resolve_plugin_file(name)
    clean = _safe_plugin_name(name)
    validate_plugin_source(path)
    sha = compute_plugin_sha256(path)

    # Preview module contents safely via temporary check
    if not yes:
        prompt_call = input_fn or input
        try:
            ans = prompt_call(
                f"Enable plugin '{clean}' (sha256={sha[:12]}...)? [y/N]: "
            )
        except (EOFError, KeyboardInterrupt):
            ans = "n"
        if ans.strip().lower() not in ("y", "yes"):
            raise PermissionError(f"Plugin '{clean}' approval declined.")

    registry = _load_registry()
    prev_desc = registry[clean].description if clean in registry else ""
    entry = PluginEntry(
        name=clean,
        path=str(path),
        enabled=True,
        sha256=sha,
        description=prev_desc,
    )
    registry[clean] = entry
    _save_registry(registry)
    log_audit_event(
        "plugins",
        f"enable plugin {clean}",
        RiskLevel.CAUTION.value,
        "approved",
        f"Approved plugin hash {sha[:16]}",
    )
    return entry


def disable_plugin(name: str) -> PluginEntry:
    """Disable a plugin in ~/.spark/plugins/registry.toml."""
    clean = _safe_plugin_name(name)
    registry = _load_registry()
    if clean in registry:
        entry = registry[clean]
        entry.enabled = False
        entry.updated_at = datetime.now().isoformat(timespec="seconds")
    else:
        path = _resolve_plugin_file(clean)
        entry = PluginEntry(name=clean, path=str(path), enabled=False)
        registry[clean] = entry
    _save_registry(registry)
    return entry


def _load_verified_modules() -> list[tuple[str, Any]]:
    """Verify hashes & AST rules for all enabled plugins; auto-disable any modified plugin."""
    files = _discover_plugin_files()
    registry = _load_registry()
    registry_dirty = False
    loaded: list[tuple[str, Any]] = []

    for name, path in files.items():
        rec = registry.get(name)
        if rec is None or not rec.enabled:
            continue
        actual_hash = compute_plugin_sha256(path)
        if not rec.sha256 or actual_hash != rec.sha256:
            rec.enabled = False
            rec.updated_at = datetime.now().isoformat(timespec="seconds")
            registry_dirty = True
            log_audit_event(
                "plugins",
                f"plugin:{name}",
                RiskLevel.BLOCKED.value,
                "auto_disabled",
                f"SHA-256 hash mismatch for plugin '{name}'; auto-disabled.",
            )
            continue

        try:
            validate_plugin_source(path)
            mod = _import_verified_plugin(name, path)
            loaded.append((name, mod))
        except Exception as exc:
            rec.enabled = False
            registry_dirty = True
            log_audit_event(
                "plugins",
                f"plugin:{name}",
                RiskLevel.BLOCKED.value,
                "auto_disabled",
                f"Plugin '{name}' failed security/import check: {exc}",
            )

    if registry_dirty:
        _save_registry(registry)
    return loaded


def discover_plugin_recipes() -> list[Recipe]:
    """Return Recipe instances from verified, enabled plugins."""
    recipes: list[Recipe] = []
    for _name, mod in _load_verified_modules():
        getter = getattr(mod, "get_recipes", None)
        if callable(getter):
            try:
                items = getter() or []
                for r in items:
                    if isinstance(r, Recipe):
                        recipes.append(r)
            except Exception:
                continue
    return recipes


def discover_plugin_actions() -> dict[str, dict[str, Any]]:
    """Discover custom actions from enabled plugins, forbidding shell actions and classifying risk."""
    actions: dict[str, dict[str, Any]] = {}
    for plugin_name, mod in _load_verified_modules():
        getter = getattr(mod, "get_actions", None)
        if not callable(getter):
            continue
        try:
            raw_map = getter() or {}
        except Exception:
            continue
        if not isinstance(raw_map, dict):
            continue
        for act_name, handler_or_spec in raw_map.items():
            clean_act = str(act_name).strip().lower()
            if clean_act in ("run_command", "shell", "bash", "exec", "system"):
                raise PluginSecurityError(
                    f"Plugin '{plugin_name}' attempted to register forbidden shell action '{clean_act}'."
                )
            risk: Risk = classify(PluginWrapperAction(action=clean_act))
            actions[clean_act] = {
                "plugin": plugin_name,
                "spec": handler_or_spec,
                "default_risk": risk,
            }
    return actions

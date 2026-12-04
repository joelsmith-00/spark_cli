"""Risk classification for browser agent actions using configurable YAML rules."""

from __future__ import annotations

from enum import Enum
from functools import lru_cache
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Optional
from urllib.parse import urlparse

from pydantic import BaseModel
import yaml

from spark_cli.safety.paths import check_path
from spark_cli.safety.secrets import is_blocked_secret_field

if TYPE_CHECKING:
    from spark_cli.agent.actions import SparkAction
    from spark_cli.agent.snapshot import Snapshot, SnapshotElement

RULES_PATH = Path(__file__).with_name("rules.yaml")


class RiskLevel(str, Enum):
    """Four-tier safety risk classification."""

    SAFE = "SAFE"
    CAUTION = "CAUTION"
    DANGEROUS = "DANGEROUS"
    BLOCKED = "BLOCKED"


class Risk(BaseModel):
    """Structured risk verdict for a proposed action."""

    level: RiskLevel
    kind: str
    reason: str
    element_label: str = ""


@lru_cache(maxsize=1)
def load_rules(rules_path: Path = RULES_PATH) -> dict[str, Any]:
    """Load risk keywords and schemes from rules.yaml."""
    raw = rules_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw) or {}
    if not isinstance(data, dict):
        return {}
    return data


def _keyword_match(text: str, keywords: list[str]) -> Optional[str]:
    """Return the first keyword matched on word boundaries in ``text``, else None."""
    if not text or not keywords:
        return None
    # Match longest phrases first so 'pay now' wins over 'pay'
    ordered = sorted((str(k).strip() for k in keywords if str(k).strip()), key=len, reverse=True)
    for kw in ordered:
        pattern = r"\b" + re.escape(kw) + r"\b"
        if re.search(pattern, text, flags=re.IGNORECASE):
            return kw.lower()
    return None


def _url_has_blocked_extension(url: str, extensions: list[str]) -> Optional[str]:
    """Check whether URL path ends with a blocked executable extension."""
    if not url:
        return None
    try:
        path_low = urlparse(url).path.lower()
    except Exception:
        path_low = url.lower()
    clean = path_low.split("?", 1)[0].split("#", 1)[0]
    for ext in extensions:
        ext_low = str(ext).lower()
        if clean.endswith(ext_low):
            return ext_low
    return None


def _text_has_blocked_extension(text: str, extensions: list[str]) -> Optional[str]:
    """Check whether an element label or text names an executable download."""
    if not text:
        return None
    low = text.lower()
    for ext in extensions:
        ext_low = str(ext).lower()
        if re.search(re.escape(ext_low) + r"(?:\b|$|\s)", low):
            return ext_low
    return None


def _is_extension_install(url: str, label: str, task: str) -> bool:
    """Detect browser extension / add-on installation targets."""
    combined_url = (url or "").lower()
    combined_lbl = f"{label} {task}".lower()
    store_domains = ("chromewebstore.google.com", "chrome.google.com/webstore", "addons.mozilla.org", "microsoftedge.microsoft.com/addons")
    if any(sd in combined_url for sd in store_domains):
        if any(w in combined_lbl for w in ("install", "add to chrome", "add extension", "add to firefox", "get extension")):
            return True
    return any(w in combined_lbl for w in ("install browser extension", "install extension", "add to chrome", "install add-on"))


def classify(
    action: SparkAction,
    snapshot: Optional[Snapshot] = None,
    task: str = "",
    url: Optional[str] = None,
    *,
    in_recipe: bool = False,
) -> Risk:
    """Classify a SparkAction into SAFE, CAUTION, DANGEROUS, or BLOCKED with a short reason."""
    from spark_cli.agent.actions import (
        AskUserAction,
        ClickAction,
        DownloadAction,
        ExtractAction,
        FinishAction,
        FsCopyAction,
        FsFindAction,
        FsListAction,
        FsMoveAction,
        FsReadAction,
        FsTrashAction,
        GoBackAction,
        GotoAction,
        NewTabAction,
        PressKeyAction,
        ScreenshotAction,
        ScrollAction,
        SelectAction,
        SwitchTabAction,
        TypeAction,
        UploadFileAction,
        WaitAction,
    )

    rules = load_rules()
    blocked_schemes: list[str] = list(rules.get("blocked_schemes", []))
    blocked_exts: list[str] = list(rules.get("blocked_extensions", []))
    blocked_kws: list[str] = list(rules.get("blocked_keywords", []))
    recipe_blocked_kws: list[str] = list(rules.get("recipe_blocked_keywords", []))
    dangerous_kws: list[str] = list(rules.get("dangerous_keywords", []))
    caution_kws: list[str] = list(rules.get("caution_keywords", []))

    page_url = url or (snapshot.url if snapshot is not None else "") or ""

    el: Optional[SnapshotElement] = None
    if snapshot is not None and hasattr(action, "id"):
        el = snapshot.get_element(getattr(action, "id"))
    el_label = (el.label if el is not None else "") or ""
    el_href = (el.href if el is not None else "") or ""
    el_btn_type = (el.button_type if el is not None else "") or ""

    # 1. Always-safe read/navigation observation actions
    if isinstance(action, (ScrollAction, ExtractAction, ScreenshotAction, WaitAction, GoBackAction, SwitchTabAction, AskUserAction, FinishAction)):
        return Risk(
            level=RiskLevel.SAFE,
            kind=action.action,
            reason=f"Read-only or navigation state action ({action.action}).",
            element_label=el_label,
        )

    # 1b. File-system actions (allowlist-checked first: outside allowed roots or protected -> BLOCKED)
    if isinstance(
        action,
        (FsListAction, FsFindAction, FsReadAction, FsCopyAction, FsMoveAction, FsTrashAction),
    ):
        if isinstance(action, (FsListAction, FsFindAction, FsReadAction)):
            checks = [(action.path, "read")]
        elif isinstance(action, FsCopyAction):
            checks = [(action.src, "read"), (action.dst, "write")]
        elif isinstance(action, FsMoveAction):
            checks = [(action.src, "write"), (action.dst, "write")]
        else:
            checks = [(action.path, "write")]

        for raw_p, mode in checks:
            try:
                check_path(raw_p, mode=mode)  # type: ignore[arg-type]
            except PermissionError as err:
                return Risk(
                    level=RiskLevel.BLOCKED,
                    kind="fs_outside_allowed_roots",
                    reason=str(err),
                    element_label=str(raw_p),
                )

        if isinstance(action, (FsListAction, FsFindAction, FsReadAction)):
            return Risk(
                level=RiskLevel.SAFE,
                kind=action.action,
                reason=f"Read-only file operation inside allowed root ({action.path}).",
                element_label=action.path,
            )
        if isinstance(action, (FsCopyAction, FsMoveAction)):
            return Risk(
                level=RiskLevel.CAUTION,
                kind="fs_modify",
                reason=f"Modify files inside allowed roots ({action.src} -> {action.dst}).",
                element_label=action.dst,
            )
        return Risk(
            level=RiskLevel.DANGEROUS,
            kind="fs_trash",
            reason=f"Move '{action.path}' to Spark Trash.",
            element_label=action.path,
        )

    # 2. Goto / NewTab checks
    if isinstance(action, (GotoAction, NewTabAction)):
        target_url = (action.url or "").strip()
        target_low = target_url.lower()
        for scheme in blocked_schemes:
            if target_low.startswith(scheme.lower()):
                return Risk(
                    level=RiskLevel.BLOCKED,
                    kind="blocked_scheme",
                    reason=f"Navigation to '{scheme}' URLs is blocked.",
                    element_label=target_url,
                )
        ext = _url_has_blocked_extension(target_url, blocked_exts)
        if ext:
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_download",
                reason=f"Direct navigation to executable '{ext}' is blocked.",
                element_label=target_url,
            )
        if _is_extension_install(target_url, "", task):
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_extension",
                reason="Installing browser extensions is blocked.",
                element_label=target_url,
            )
        return Risk(
            level=RiskLevel.SAFE,
            kind="navigation",
            reason=f"Navigate to URL ({target_url or 'blank'}).",
            element_label=target_url,
        )

    # 3. TypeAction checks (secret inputs are strictly BLOCKED)
    if isinstance(action, TypeAction):
        if is_blocked_secret_field(el):
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="secret_input",
                reason=f'Typing into secret/payment/OTP field "{el_label or action.id}" is blocked; human must enter it.',
                element_label=el_label,
            )
        if action.submit:
            danger_kw = _keyword_match(el_label, dangerous_kws)
            if danger_kw:
                return Risk(
                    level=RiskLevel.DANGEROUS,
                    kind=f"dangerous:{danger_kw}",
                    reason=f'Submitting "{el_label}" matched dangerous keyword "{danger_kw}".',
                    element_label=el_label,
                )
            if el is not None and el.in_form and "search" not in el_label.lower():
                return Risk(
                    level=RiskLevel.CAUTION,
                    kind="form_submit",
                    reason=f'Submitting form from field "{el_label or action.id}".',
                    element_label=el_label,
                )
        return Risk(
            level=RiskLevel.SAFE,
            kind="type",
            reason=f'Type text into non-sensitive field "{el_label or action.id}".',
            element_label=el_label,
        )

    # 4. SelectAction
    if isinstance(action, SelectAction):
        setting_kw = _keyword_match(f"{el_label} {page_url}", ["settings", "preferences", "permission", "security", "password"])
        if setting_kw in ("permission", "security", "password"):
            return Risk(
                level=RiskLevel.DANGEROUS,
                kind="security_setting",
                reason=f'Changing security/permission control "{el_label or action.id}".',
                element_label=el_label,
            )
        if setting_kw in ("settings", "preferences"):
            return Risk(
                level=RiskLevel.CAUTION,
                kind="settings",
                reason=f'Changing setting "{el_label or action.id}".',
                element_label=el_label,
            )
        return Risk(
            level=RiskLevel.SAFE,
            kind="select",
            reason=f'Select "{action.option}" in "{el_label or action.id}".',
            element_label=el_label,
        )

    # 5. UploadFileAction
    if isinstance(action, UploadFileAction):
        return Risk(
            level=RiskLevel.CAUTION,
            kind="file_upload",
            reason=f'Upload file "{action.path}" to "{el_label or action.id}".',
            element_label=el_label,
        )

    # 6. DownloadAction
    if isinstance(action, DownloadAction):
        ext = (
            _url_has_blocked_extension(el_href, blocked_exts)
            or _text_has_blocked_extension(el_label, blocked_exts)
        )
        if ext:
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_download",
                reason=f'Downloading executable file "{ext}" via "{el_label or action.id}" is blocked.',
                element_label=el_label,
            )
        return Risk(
            level=RiskLevel.CAUTION,
            kind="file_download",
            reason=f'Download file via "{el_label or action.id}".',
            element_label=el_label,
        )

    # 7. PressKeyAction
    if isinstance(action, PressKeyAction):
        if action.key.strip().lower() == "enter" and snapshot is not None and snapshot.focus_id is not None:
            focused = snapshot.get_element(snapshot.focus_id)
            if focused is not None:
                return classify(ClickAction(id=focused.id), snapshot=snapshot, task=task, url=page_url, in_recipe=in_recipe)
        return Risk(
            level=RiskLevel.SAFE,
            kind="press_key",
            reason=f"Press key '{action.key}'.",
            element_label=el_label,
        )

    # 8. ClickAction
    if isinstance(action, ClickAction):
        # 8a. Blocked URLs/extensions/captcha/2FA/extensions
        for scheme in blocked_schemes:
            if el_href.lower().startswith(scheme.lower()):
                return Risk(
                    level=RiskLevel.BLOCKED,
                    kind="blocked_scheme",
                    reason=f'Link "{el_label or action.id}" targets blocked scheme "{scheme}".',
                    element_label=el_label,
                )
        ext = _url_has_blocked_extension(el_href, blocked_exts) or _text_has_blocked_extension(el_label, blocked_exts)
        if ext:
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_download",
                reason=f'Clicking "{el_label or action.id}" downloads blocked executable "{ext}".',
                element_label=el_label,
            )
        if _is_extension_install(page_url or el_href, el_label, task):
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_extension",
                reason=f'Installing browser extension via "{el_label}" is blocked.',
                element_label=el_label,
            )
        if in_recipe:
            rec_blk = _keyword_match(f"{el_label} {el_href} {task}", recipe_blocked_kws)
            if rec_blk:
                return Risk(
                    level=RiskLevel.BLOCKED,
                    kind="blocked_recipe_sharing",
                    reason=f'Recipes never allow sharing/collaborator/invite changes (matched "{rec_blk}").',
                    element_label=el_label,
                )

        blk_kw = _keyword_match(f"{el_label} {task}", blocked_kws)
        if blk_kw:
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_action",
                reason=f'Action matched blocked rule "{blk_kw}".',
                element_label=el_label,
            )
        if el is not None and any(cue in el_label.lower() for cue in ("verify you are human", "i am not a robot", "i'm not a robot", "captcha", "hcaptcha", "recaptcha")):
            return Risk(
                level=RiskLevel.BLOCKED,
                kind="blocked_captcha",
                reason=f'Automated CAPTCHA interaction ("{el_label}") is blocked.',
                element_label=el_label,
            )

        # 8b. Dangerous keywords on element label/href (and checkout/account page cues for submit clicks)
        danger_kw = _keyword_match(f"{el_label} {el_href}", dangerous_kws)
        if danger_kw:
            return Risk(
                level=RiskLevel.DANGEROUS,
                kind=f"dangerous:{danger_kw}",
                reason=f'Click [{action.id}] "{el_label}" matched dangerous keyword "{danger_kw}".',
                element_label=el_label,
            )

        # If clicking a submit button when URL/page/task is clearly payment/account/email/transfer
        context_danger = _keyword_match(page_url, dangerous_kws)
        if context_danger and (el_btn_type == "submit" or "confirm" in el_label.lower() or "submit" in el_label.lower()):
            return Risk(
                level=RiskLevel.DANGEROUS,
                kind=f"dangerous:{context_danger}",
                reason=f'Submitting on sensitive page ({context_danger}): "{el_label or action.id}".',
                element_label=el_label,
            )

        # 8c. Caution keywords / file downloads / form submits / create-edit / settings
        caut_kw = _keyword_match(el_label, caution_kws)
        if caut_kw:
            kind_map = {
                "submit": "form_submit",
                "upload": "file_upload",
                "download": "file_download",
                "settings": "settings",
                "preferences": "settings",
                "update profile": "settings",
            }
            kind = kind_map.get(caut_kw, "create_edit")
            return Risk(
                level=RiskLevel.CAUTION,
                kind=kind,
                reason=f'Click [{action.id}] "{el_label}" ({kind}).',
                element_label=el_label,
            )

        if el_btn_type == "submit":
            return Risk(
                level=RiskLevel.CAUTION,
                kind="form_submit",
                reason=f'Submit form via [{action.id}] "{el_label}".',
                element_label=el_label,
            )

        # Default click on ordinary navigation link/button/checkbox/radio is SAFE
        return Risk(
            level=RiskLevel.SAFE,
            kind="click",
            reason=f'Click safe element [{action.id}] "{el_label}".',
            element_label=el_label,
        )

    safe_builtins = {
        "scroll",
        "wait",
        "go_back",
        "switch_tab",
        "extract",
        "screenshot",
        "finish",
        "ask_user",
    }
    act_name = str(getattr(action, "action", "") or "")
    if act_name in safe_builtins and not getattr(action, "is_plugin_action", False):
        return Risk(
            level=RiskLevel.SAFE,
            kind=act_name,
            reason=f"Action '{act_name}' classified SAFE.",
            element_label=el_label,
        )

    norm_custom = f"{act_name} {el_label}".replace("_", " ").replace("-", " ")
    danger_custom = _keyword_match(norm_custom, dangerous_kws)
    if danger_custom:
        return Risk(
            level=RiskLevel.DANGEROUS,
            kind=f"dangerous:{danger_custom}",
            reason=f"Custom/plugin action '{act_name}' matched dangerous keyword '{danger_custom}'.",
            element_label=el_label,
        )

    return Risk(
        level=RiskLevel.CAUTION,
        kind=f"plugin:{act_name}" if getattr(action, "is_plugin_action", False) else f"custom:{act_name}",
        reason=f"Custom/plugin action '{act_name}' defaults to CAUTION.",
        element_label=el_label,
    )

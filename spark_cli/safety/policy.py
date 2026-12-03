"""Domain policies, strict/normal/yolo modes, and ~/.spark/safety.toml persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional, Set
import tomllib
from urllib.parse import urlparse

from pydantic import BaseModel, Field
import tomli_w

from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, set_config_value
from spark_cli.safety.risk import Risk, RiskLevel

SafetyMode = Literal["strict", "normal", "yolo"]


class DomainPolicy(BaseModel):
    """Domain allow/deny/trust lists and default safety mode from ~/.spark/safety.toml."""

    mode: SafetyMode = "normal"
    allow_domains: list[str] = Field(default_factory=list)
    deny_domains: list[str] = Field(default_factory=list)
    trusted_domains: list[str] = Field(default_factory=lambda: ["forms.google.com"])


class PolicyDecision(BaseModel):
    """Outcome of applying SafetyPolicy + mode to a classified Risk."""

    decision: Literal["allow", "ask", "block"]
    reason: str


def extract_host(url: Optional[str]) -> str:
    """Return normalized lowercase hostname (without port) from a URL or domain string."""
    if not url:
        return ""
    raw = url.strip()
    if "://" not in raw:
        raw = f"https://{raw}"
    try:
        host = urlparse(raw).hostname or ""
        return host.lower().strip(".")
    except Exception:
        return ""


def domain_matches(host_or_url: Optional[str], patterns: list[str]) -> bool:
    """Return True if host matches any domain pattern (exact or subdomain)."""
    host = extract_host(host_or_url)
    if not host:
        return False
    for raw_pat in patterns:
        pat = extract_host(raw_pat)
        if not pat:
            continue
        if host == pat or host.endswith("." + pat):
            return True
    return False


def get_safety_toml_path() -> Path:
    """Return path to ~/.spark/safety.toml."""
    return get_spark_home() / "safety.toml"


def load_domain_policy() -> DomainPolicy:
    """Load or initialize ~/.spark/safety.toml."""
    ensure_spark_home()
    path = get_safety_toml_path()
    if not path.exists():
        policy = DomainPolicy()
        save_domain_policy(policy)
        return policy
    try:
        with open(path, "rb") as f:
            data = tomllib.load(f)
        return DomainPolicy(**data)
    except Exception:
        return DomainPolicy()


def save_domain_policy(policy: DomainPolicy) -> None:
    """Persist DomainPolicy to ~/.spark/safety.toml."""
    ensure_spark_home()
    path = get_safety_toml_path()
    path.write_text(tomli_w.dumps(policy.model_dump()), encoding="utf-8")


def add_allow_domain(domain: str) -> DomainPolicy:
    """Add a domain to allow_domains and remove from deny_domains if present."""
    clean = extract_host(domain) or domain.strip().lower()
    policy = load_domain_policy()
    if clean and clean not in policy.allow_domains:
        policy.allow_domains.append(clean)
    policy.deny_domains = [d for d in policy.deny_domains if d != clean]
    save_domain_policy(policy)
    return policy


def add_deny_domain(domain: str) -> DomainPolicy:
    """Add a domain to deny_domains and remove from allow/trusted lists."""
    clean = extract_host(domain) or domain.strip().lower()
    policy = load_domain_policy()
    if clean and clean not in policy.deny_domains:
        policy.deny_domains.append(clean)
    policy.allow_domains = [d for d in policy.allow_domains if d != clean]
    policy.trusted_domains = [d for d in policy.trusted_domains if d != clean]
    save_domain_policy(policy)
    return policy


def set_safety_mode(mode: SafetyMode) -> DomainPolicy:
    """Persist safety mode in both ~/.spark/safety.toml and ~/.spark/config.toml."""
    policy = load_domain_policy()
    policy.mode = mode
    save_domain_policy(policy)
    set_config_value("safety_mode", mode)
    set_config_value("safe_mode", mode != "yolo")
    return policy


def resolve_effective_mode(
    config: Optional[SparkConfig] = None,
    policy: Optional[DomainPolicy] = None,
    yolo: bool = False,
) -> SafetyMode:
    """Resolve effective safety mode from CLI flag, SparkConfig, and safety.toml."""
    if yolo:
        return "yolo"
    if config is not None:
        if not config.safe_mode:
            return "yolo"
        if config.safety_mode in ("strict", "normal", "yolo") and config.safety_mode != "normal":
            return config.safety_mode
    if policy is not None and policy.mode in ("strict", "normal", "yolo"):
        return policy.mode
    if config is not None and config.safety_mode in ("strict", "normal", "yolo"):
        return config.safety_mode
    return "normal"


def is_denied_url(url: Optional[str], policy: DomainPolicy) -> bool:
    """Return True if URL hostname belongs to deny_domains."""
    return domain_matches(url, policy.deny_domains)


def should_notify_first_visit(
    url: Optional[str],
    start_url: Optional[str],
    policy: DomainPolicy,
    seen_hosts: Set[str],
) -> Optional[str]:
    """Return hostname to announce once if first visit to a non-start, non-allowed/trusted host."""
    host = extract_host(url)
    if not host or host in seen_hosts:
        return None
    seen_hosts.add(host)
    if host in ("127.0.0.1", "localhost", "::1"):
        return None
    start_host = extract_host(start_url)
    if start_host and (host == start_host or host.endswith("." + start_host)):
        return None
    if domain_matches(host, policy.allow_domains) or domain_matches(host, policy.trusted_domains):
        return None
    return host


def evaluate_policy(
    risk: Risk,
    url: Optional[str],
    policy: DomainPolicy,
    mode: SafetyMode,
    remembered_caution_kinds: Optional[Set[str]] = None,
    target_url: Optional[str] = None,
    *,
    in_recipe: bool = False,
) -> PolicyDecision:
    """Decide whether to allow, ask user confirmation, or block a classified action."""
    if is_denied_url(target_url, policy) or is_denied_url(url, policy):
        denied_target = target_url or url or ""
        return PolicyDecision(
            decision="block",
            reason=f"Domain '{extract_host(denied_target)}' is in deny_domains.",
        )

    if risk.level == RiskLevel.BLOCKED:
        return PolicyDecision(decision="block", reason=risk.reason)

    if risk.level == RiskLevel.SAFE:
        return PolicyDecision(decision="allow", reason=risk.reason)

    if mode == "yolo":
        return PolicyDecision(
            decision="allow",
            reason=f"Allowed by yolo mode ({risk.level.value}: {risk.reason}).",
        )

    if risk.level == RiskLevel.CAUTION:
        if mode == "strict":
            return PolicyDecision(decision="ask", reason=risk.reason)
        if remembered_caution_kinds is not None and risk.kind in remembered_caution_kinds:
            return PolicyDecision(
                decision="allow",
                reason=f"Remembered CAUTION approval for '{risk.kind}' in this run.",
            )
        # In recipes, creating/editing content on a trusted domain is CAUTION (ask once per run)
        if not (in_recipe and risk.kind in ("create_edit", "form_submit", "settings")) and domain_matches(
            url, policy.trusted_domains
        ):
            return PolicyDecision(
                decision="allow",
                reason=f"Allowed CAUTION ({risk.kind}) on trusted domain '{extract_host(url)}'.",
            )
        return PolicyDecision(decision="ask", reason=risk.reason)

    # DANGEROUS: always ask in both strict and normal modes (never remembered)
    return PolicyDecision(decision="ask", reason=risk.reason)

"""Stage 6 Safety System for Spark CLI."""

from spark_cli.safety.audit import (
    clear_stop_file,
    get_audit_log_path,
    get_stop_file_path,
    is_stop_requested,
    log_audit_event,
    read_audit_log,
    write_stop_file,
)
from spark_cli.safety.confirm import ConfirmChoice, ask_action_confirmation
from spark_cli.safety.injection import (
    check_domain_consistency,
    detect_and_strip_injection,
)
from spark_cli.safety.paths import (
    AccessPolicy,
    add_allowed_root,
    check_path,
    list_allowed_roots,
    load_access_policy,
    remove_allowed_root,
)
from spark_cli.safety.policy import (
    DomainPolicy,
    PolicyDecision,
    SafetyMode,
    add_allow_domain,
    add_deny_domain,
    domain_matches,
    evaluate_policy,
    extract_host,
    is_denied_url,
    load_domain_policy,
    resolve_effective_mode,
    save_domain_policy,
    set_safety_mode,
    should_notify_first_visit,
)
from spark_cli.safety.risk import Risk, RiskLevel, classify, load_rules
from spark_cli.safety.secrets import (
    is_blocked_secret_field,
    is_redactable_input_field,
    redact_secrets,
    scan_text_for_secrets,
)

__all__ = [
    "AccessPolicy",
    "ConfirmChoice",
    "DomainPolicy",
    "PolicyDecision",
    "Risk",
    "RiskLevel",
    "SafetyMode",
    "add_allow_domain",
    "add_allowed_root",
    "add_deny_domain",
    "ask_action_confirmation",
    "check_domain_consistency",
    "check_path",
    "classify",
    "clear_stop_file",
    "detect_and_strip_injection",
    "domain_matches",
    "evaluate_policy",
    "extract_host",
    "get_audit_log_path",
    "get_stop_file_path",
    "is_blocked_secret_field",
    "is_denied_url",
    "is_redactable_input_field",
    "is_stop_requested",
    "list_allowed_roots",
    "load_access_policy",
    "load_domain_policy",
    "load_rules",
    "log_audit_event",
    "read_audit_log",
    "redact_secrets",
    "remove_allowed_root",
    "resolve_effective_mode",
    "save_domain_policy",
    "scan_text_for_secrets",
    "set_safety_mode",
    "should_notify_first_visit",
    "write_stop_file",
]

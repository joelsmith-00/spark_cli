"""RAG retrieval hints, secret redaction, and run memory persistence."""

from __future__ import annotations

import hashlib
from typing import Any, Optional, Sequence
from urllib.parse import urlparse

from spark_cli.agent.actions import SparkAction, TypeAction
from spark_cli.agent.snapshot import Snapshot
from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.rag.retriever import retrieve
from spark_cli.rag.store import RAGStore
from spark_cli.safety.secrets import (
    is_redactable_input_field,
    redact_secrets,
    scan_text_for_secrets,
)

SECRET_FIELD_CUES: tuple[str, ...] = (
    "password",
    "passwd",
    "passcode",
    "secret",
    "token",
    "api key",
    "apikey",
    "email",
    "e-mail",
    "phone",
    "mobile",
    "tel",
    "ssn",
    "social security",
    "credit card",
    "card number",
    "cvv",
    "cvc",
)

CREDENTIAL_FIELD_CUES: tuple[str, ...] = (
    "password",
    "passwd",
    "passcode",
    "secret",
    "token",
    "api key",
    "apikey",
    "ssn",
    "social security",
    "credit card",
    "card number",
    "cvv",
    "cvc",
)


def is_sensitive_input_field(label: str, value: Optional[str] = None, autocomplete: Optional[str] = None) -> bool:
    """Return True if an input element looks like a password, email, phone, card, or secret field."""
    return is_redactable_input_field(label, value=value, autocomplete=autocomplete)


def is_credential_input_field(label: str, value: Optional[str] = None, autocomplete: Optional[str] = None) -> bool:
    """Return True only for true secrets/passwords (never normal email/phone form inputs in live prompts)."""
    ac_low = (autocomplete or "").lower()
    if any(k in ac_low for k in ("password", "cc-", "one-time-code")):
        return True
    combined = f"{label or ''} {value or ''}".lower()
    return any(cue in combined for cue in CREDENTIAL_FIELD_CUES)


def redact_action_dict(action: SparkAction, snapshot: Optional[Snapshot]) -> dict[str, Any]:
    """Convert an action to a dict with typed secrets/personal info redacted."""
    data = action.model_dump()
    if isinstance(action, TypeAction):
        label = ""
        val = None
        ac = None
        if snapshot is not None:
            el = snapshot.get_element(action.id)
            if el is not None:
                label = el.label
                val = el.value
                ac = el.autocomplete
        if is_sensitive_input_field(label, val, ac) or scan_text_for_secrets(action.text):
            data["text"] = "[REDACTED]"
    return data


def redact_prompt_secrets(prompt_text: str) -> str:
    """Mask inline tokens, cards, SSNs, emails, and phones before saving logs/RAG/dataset."""
    return redact_secrets(prompt_text)


def extract_domain(url: Optional[str]) -> str:
    """Extract normalized domain from a URL, or 'general' if empty."""
    if not url:
        return "general"
    try:
        parsed = urlparse(url if "://" in url else f"https://{url}")
        return (parsed.netloc or "general").lower()
    except Exception:
        return "general"


def _is_loopback_url(url: Optional[str]) -> bool:
    if not url:
        return False
    host = (urlparse(url).hostname or "").strip().lower()
    return host in {"127.0.0.1", "localhost", "::1"}


def get_hints_for_task(
    task: str,
    url: Optional[str] = None,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
    k: int = 3,
) -> list[str]:
    """Query past_runs, site_memory, and recipes collections for relevant short hints."""
    if store is None and _is_loopback_url(url):
        return []
    domain = extract_domain(url)
    query = f"{task} {domain}".strip()
    try:
        emb_provider = provider or get_provider(config=config, warn_on_fallback=False)
        rag_store = store or RAGStore()
        results = retrieve(
            query=query,
            collections=("past_runs", "site_memory", "recipes"),
            k=k,
            store=rag_store,
            provider=emb_provider,
        )
        hints: list[str] = []
        for item in results:
            doc = (item.get("document") or "").replace("\n", " ").strip()
            low_doc = doc.lower()
            if "domain: 127.0.0.1" in low_doc or "domain: localhost" in low_doc or "site 127.0.0.1:" in low_doc or "site localhost:" in low_doc:
                continue
            if doc and float(item.get("score", 0.0)) > 0.15:
                hints.append(doc[:180])
        return hints[:k]
    except Exception:
        return []


def record_successful_run_memory(
    task: str,
    final_url: Optional[str],
    action_summaries: Sequence[str],
    result_text: str,
    config: Optional[SparkConfig] = None,
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
) -> None:
    """Persist a redacted summary of a successful run to `past_runs` and `site_memory`."""
    if store is None and _is_loopback_url(final_url):
        return
    domain = extract_domain(final_url)
    steps_summary = " -> ".join(action_summaries[:12])
    safe_result = redact_prompt_secrets(result_text[:200])

    past_run_doc = redact_prompt_secrets(
        f"Task: {task} | Domain: {domain} | "
        f"Actions: {steps_summary} | Result: {safe_result}"
    )

    try:
        emb_provider = provider or get_provider(config=config, warn_on_fallback=False)
        rag_store = store or RAGStore()

        run_hash = hashlib.sha256(past_run_doc.encode("utf-8")).hexdigest()[:12]
        vecs = emb_provider.embed([past_run_doc])
        if vecs:
            rag_store.add_chunks(
                collection_name="past_runs",
                ids=[f"run_{run_hash}"],
                documents=[past_run_doc],
                embeddings=vecs,
                metadatas=[{"domain": domain, "source": f"past_run:{domain}"}],
            )

        # Write a concise line to site_memory on first success for this domain
        if domain and domain != "general":
            col = rag_store.get_collection("site_memory")
            existing = col.get(where={"domain": domain})
            if not existing or not existing.get("ids"):
                site_doc = f"Site {domain}: worked well with {steps_summary[:120]}"
                site_vecs = emb_provider.embed([site_doc])
                if site_vecs:
                    rag_store.add_chunks(
                        collection_name="site_memory",
                        ids=[f"site_{domain}"],
                        documents=[site_doc],
                        embeddings=site_vecs,
                        metadatas=[{"domain": domain, "source": f"site_memory:{domain}"}],
                    )
    except Exception:
        # Never break a completed run if local embedding model is unavailable
        pass

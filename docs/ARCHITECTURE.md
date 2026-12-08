# Spark CLI Architecture

Spark CLI separates intent routing, recipe orchestration, agent execution, safety policy enforcement, and local storage into clear layers.

```mermaid
flowchart TD
    CLI["Spark CLI (Typer + Rich)"] --> Router["Deterministic Router (router.py / registry.py)"]
    Router -->|"File / Index / Office / Notes"| LocalTools["Local Files, FTS5 Index, Office/PDF, RAG & Notes"]
    Router -->|"Matched Workflow"| Recipes["Recipe Engine (Forms, Docs, Classroom, Mail, Templates)"]
    Router -->|"Open-Ended Task"| AgentLoop["Agent Loop (Planner, Snapshot, Guardrails, Replay)"]

    Recipes --> SafetyGate["Stage 6 Safety Gate (Risk Classifier, Allowlist, Injection Scan, Audit Log, STOP)"]
    AgentLoop --> SafetyGate
    LocalTools --> SafetyGate

    SafetyGate --> Browser["Playwright Browser Engine (Persistent Profile + Handoff)"]
    SafetyGate --> Mail["Gmail Reader & Sequentially Confirmed Sender"]
    SafetyGate --> FS["Allowlisted Non-Destructive Filesystem"]

    AgentLoop --> LLM["Local LLM Provider (Ollama Qwen2.5 + Cloud Fallbacks)"]
    Recipes --> LLM
    LocalTools --> LLM
    LLM --> Store["Local Knowledge & Eval (~/.spark/rag, index.db, eval/, train/)"]
```

## Key Layers
- **CLI & Interactive Session (`spark_cli/main.py`, `spark_cli/ui/`):** Command parsing, guided `setup`, diagnostics (`doctor`, `selftest`, `audit-repo`), and persistent Rich chat (`spark chat`).
- **Router & Recipe Engine (`spark_cli/files/router.py`, `spark_cli/recipes/`):** Deterministic matching for common workflows plus JSON-driven browser/local recipes and the resumable job queue (`spark_cli/queue/`).
- **Agent Loop (`spark_cli/agent/`):** Token-budgeted DOM/ARIA snapshots (`snapshot.py`), single-step JSON action execution (`executor.py`), stuck/repeat guardrails (`guard.py`), and JSONL replayable run logs (`runlog.py`).
- **Safety Gate (`spark_cli/safety/`):** Path canonicalization & allowlisting (`check_path`), action risk classifier (`rules.yaml`), secret redaction, prompt-injection stripping, interactive confirmations, append-only audit log, and `~/.spark/STOP`.
- **Productivity & Fine-Tuning (`office/`, `index/`, `classroom/`, `mail/`, `train/`):** Local-first document/index/notes tooling alongside privacy-audited dataset generation, Colab QLoRA kit, and mock-page evaluation harness.

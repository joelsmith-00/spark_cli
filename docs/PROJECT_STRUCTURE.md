# Project Structure

Spark CLI uses a clean standard Python package layout at the repository root:

```text
spark_cli/                  Repository root
├── AGENTS.md               Onboarding & guardrail rules for coding agents
├── CHANGELOG.md            Release history (Keep a Changelog format)
├── CONTRIBUTING.md         Developer & PR guidelines
├── LICENSE                 MIT license
├── README.md               Main user guide and quickstart
├── SECURITY.md             Safety model, privacy guarantees, reporting
├── llms.txt                Machine-readable repository summary for AI tools
├── install.sh              Idempotent installer & uninstaller (Linux / macOS / WSL2)
├── pyproject.toml          Packaging metadata, extras, and `spark` entry point
├── docs/                   User & contributor documentation
│   ├── ARCHITECTURE.md     System architecture diagram & module responsibilities
│   ├── DEMO.md             Scripted offline demo
│   ├── INSTALL_WITH_AI.md  Guarded copy-paste prompt for AI coding assistants
│   ├── PROJECT_STRUCTURE.md This directory overview
│   └── WINDOWS.md          Windows installation guide via WSL2 (untested)
├── scripts/                Helper scripts (demo, release, clean-room install tests)
├── site/                   Static GitHub Pages website (HTML/CSS/JS, zero CDN/trackers)
├── spark_cli/              Main Python package
│   ├── main.py             Typer CLI entry points & subcommands
│   ├── config.py           Settings loader (`~/.spark/config.toml`)
│   ├── audit_repo.py       Repo secret/privacy/hygiene auditor (`spark audit-repo`)
│   ├── status.py           Offline & live feature status table (`/status`)
│   ├── updater.py          GitHub release check & interactive updater (`spark update`)
│   ├── agent/              Browser snapshot, planner, loop, completion, runlog
│   ├── batch/              CSV/TXT batch execution
│   ├── browser/            Playwright wrapper, saved profiles, human handoff
│   ├── chat/               Persistent multi-turn browser chat
│   ├── classroom/          Read-only Google Classroom downloader & local notes Q&A
│   ├── docs/               Google Docs letters & local A4 DOCX/PDF builder
│   ├── eval/               Offline & model comparison evaluation harness
│   ├── files/              Allowlisted local file tools & natural-language router
│   ├── index/              Local SQLite FTS5 file index & semantic reranker
│   ├── jobs/               Background multi-tab job queue & resource guard
│   ├── mail/               Read-only Gmail reader & typed-confirm file sender
│   ├── office/             Word/Excel/PPTX/PDF tools, doc-from-reference, fill-template
│   ├── paper/              Guided section-by-section paper collector & Docs builder
│   ├── pdfx/               PDF analysis, AcroForm/flat-form fill & layout clone
│   ├── plugins/            Hash-verified read-only plugin manager
│   ├── providers/          Local Ollama & optional provider adapters
│   ├── rag/                ChromaDB + grounded citation RAG
│   ├── recipes/            Structured deterministic workflows (Forms, YouTube, etc.)
│   ├── safety/             Classifier rules, allowlist, secret redaction, audit log
│   ├── scheduler/          Cron schedule manager (strict safe unattended rules)
│   ├── train/              Privacy-audited LoRA dataset builder & Colab training kit
│   ├── ui/                 Interactive prompt_toolkit session, welcome logo & theme
│   └── workspace/          Spark workspace folder (`init`, `sort`, `undo`, `watch`, lookup)
└── tests/                  Offline unit & regression tests (run with `pytest -m "not live"`)
```

Runtime state (profiles, runs, SQLite index, allowlist config, audit logs, and debug screenshots) always lives outside the repository under `~/.spark/` and `~/Videos/spark/` (never committed).

# Changelog

All notable changes to Spark CLI are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.1.0] - 2026-12-17

### Added
- **Installer, Uninstaller & Updater:** POSIX bash `./install.sh` (`--yes`, `--dry-run`, `--dir`, `--no-ollama`, `--no-optional`, `--model`, `--uninstall`) with OS/package-manager/RAM detection, `spark update` and `spark version --check` (`spark_cli/updater.py`).
- **Static Project Website (`site/`):** Accessible dark/light single-page landing site with animated CLI demo, inline SVG pipeline, OS install tabs, reduced-motion support, `ai-prompt.txt` loader, and GitHub Pages workflow (`.github/workflows/pages.yml`).
- **Clean-Room Verification & Release Tooling:** `scripts/fresh_install_test.sh`, `.github/workflows/install-test.yml`, `scripts/make_release.sh`, `docs/INSTALL_WITH_AI.md`, `AGENTS.md`, `llms.txt`, `docs/WINDOWS.md`, `docs/PROJECT_STRUCTURE.md`, and `docs/FAQ.md`.
- **Spark Workspace & Safer Prompts (Stages 11–17):** New UI layout, `/status`, latency pass, loop completion detection, multi-tab background jobs, PDF form/document layout cloning (`fill-pdf`, two-column paper clone), guided Docs paper workflow (`spark paper`), pre-allowlist path validation, and `spark workspace` (`init`, `sort`, `undo`, `watch`, `status`).

## [1.0.0] - 2026-12-08

### Added
- **Stage 1 — Core CLI & Health Checks:** `spark` CLI entrypoint, TOML configuration (`~/.spark/config.toml`), and `spark doctor` / `spark setup`.
- **Stage 2 / 2.5 — Local AI & Rich TUI:** Ollama-first provider (`qwen2.5`), cloud fallbacks, ChromaDB RAG knowledge indexing (`spark ingest`, `spark ask`), and Rich live dashboard.
- **Stage 3 / 4 / 5 — Browser Engine & Agent Loop:** Persistent Playwright Chromium session (`spark login`), DOM/ARIA snapshots (`<page>` budget), planner/executor loop, reliability guards, and human handoff (`wait_for_human`).
- **Stage 6 — Safety System:** Policy engine (`rules.yaml`), 4-tier risk classifier (`SAFE`, `CAUTION`, `DANGEROUS`, `BLOCKED`), path allowlist (`spark access`), secret redaction, prompt-injection stripping, audit logs (`~/.spark/audit.log`), and `~/.spark/STOP` kill switch.
- **Stage 7 / 7.5 — Recipes, Sessions, Replay, Queue, Batch & Scheduling:** Deterministic recipe engine (`page-summarizer`, `data-scraper`, `google-form`, `quiz-from-pdf`, `youtube-upload`), persistent chat (`spark chat`), resumable queues (`spark queue`), batch runs (`spark batch`), HTML run reports, and unattended `cron` scheduling (`spark schedule`).
- **Stage 8 — Personal Productivity Suite:** Local filesystem tools & desktop app launcher, SQLite FTS5 file index (`spark index`, `spark where`, `spark ask-files`, `spark duplicates`), offline Word/Excel/PowerPoint/PDF tools (`spark office`), letter drafting (`spark letter`), template paper/presentation filling (`spark paper-from-template`, `spark fill-template`), read-only Google Classroom downloader & class notes RAG (`spark classroom`, `spark notes`), and Gmail reader + strictly confirmed sequential file sender (`spark mail`).
- **Stage 9 — Dataset Builder, Colab QLoRA Kit & Eval Harness:** Privacy-audited opt-in dataset builder with deterministic synthetic episodes (`spark dataset`), Colab/Kaggle QLoRA notebook + GGUF exporter (`spark train`), local mock-page benchmark suite (`spark eval`), GGUF Ollama importer (`spark models import-gguf`), and >5-point regression guard.
- **Stage 10 — Hardening, Selftest, Packaging & Release:** `spark audit-repo`, quick eval suite, `spark selftest`, enhanced `spark doctor` and `spark setup`, finalized `pyproject.toml`, documentation, and CI workflow.

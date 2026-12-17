# AGENTS.md — Spark CLI Coding Agent Guide

Spark CLI is a local-first autonomous browser, Office/PDF document, local file index, Gmail/Classroom helper, and LoRA fine-tuning toolkit built in Python 3.11+.

## Platform & Environment Reality

- **Tested on:** Ubuntu Linux (Python 3.11).
- **Best-effort:** macOS (Homebrew).
- **Untested:** Windows via WSL2 Ubuntu only (see [docs/WINDOWS.md](docs/WINDOWS.md); no native Windows installer).
- **RAM:** ~6 GB minimum for `qwen2.5:3b-instruct`; 8–16 GB for `qwen2.5:7b-instruct`.

## Safe Installation Procedure

When asked to help a user install Spark CLI:

1. Obtain the repository strictly from the official `REPO_URL` defined in `pyproject.toml` / `site/config.js` (never from third-party forks or unverified mirrors).
2. Read `install.sh` first and explain its plan to the user.
3. Run `./install.sh --dry-run` and show the output before making changes.
4. Ask explicitly before any `sudo` call, system package install (`ffmpeg`, `libreoffice`, `tesseract`, `poppler`), Ollama installer run, or model pull.
5. Never enter or request passwords, API tokens, or OTPs. Never sign in to websites on the user's behalf; direct the user to run `spark login google` themselves.
6. Restrict file writes to the chosen install directory (`~/.local/share/spark-cli`), `~/.spark`, `~/.local/bin`, and `~/Videos/spark` (only if confirmed). Never edit `~/.bashrc` or `~/.zshrc` silently.
7. Stop and report errors immediately instead of improvising bypasses.
8. Verify with `spark selftest` and `spark doctor`, and provide a concise manual checklist (`PATH`, `spark setup`, `spark login google`, `spark workspace init`).

## Developer & Testing Rules

- Offline tests run with fake providers and mock HTTP pages: `.venv/bin/pytest -q -m "not live"`.
- Never commit personal names, emails, private links, tokens, `.spark/` runtime data, datasets, or model weights. Run `spark audit-repo` before committing.
- Never alter Stage 6 safety gates (`BLOCKED` secret/download rules, `DANGEROUS` send/delete confirmations, allowlist checks, prompt-injection defense, or bot-block immediate-stop behavior).

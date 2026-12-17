# Install Spark CLI with an AI Coding Assistant

Use this guarded prompt with **Claude Code**, **Gemini CLI**, **GitHub Copilot CLI**, **Cursor**, or another coding agent. Every safety boundary is explicit: the assistant must preview first, ask before any `sudo` or download, and leave logins and credentials completely to you.

---

## Copy-Paste Prompt

<!-- AI_PROMPT_START -->
```text
Help me install Spark CLI cleanly and safely on this machine. Follow every rule strictly:

1. Source of truth: Clone ONLY from the official repository URL set in REPO_URL (from site/config.js or pyproject.toml, e.g. https://github.com/OWNER/spark_cli.git). Never install from third-party forks, unknown scripts, or unverified mirrors.
2. Inspect first: Before executing anything, read install.sh in full and summarize what it intends to do.
3. Dry run first: Run `./install.sh --dry-run` first and show me the exact installation plan before creating files or installing dependencies.
4. Ask before every privileged or network-heavy step: Ask me explicitly before running any `sudo` command, installing optional system packages (ffmpeg, libreoffice, tesseract, poppler), installing Ollama, or downloading any model weights (show approximate sizes first).
5. Credentials & logins: NEVER ask for, read, or enter passwords, API keys, OTPs, or secret tokens. NEVER sign in to Google or any website on my behalf — when a browser session is needed, stop and tell me to run `spark login google` myself.
6. Strict path scope: Make NO changes outside the install directory (`~/.local/share/spark-cli` or the directory I confirm), `~/.spark`, `~/.local/bin`, and `~/Videos/spark` (if I choose to initialize the Spark workspace). Do NOT modify `~/.bashrc` or shell startup files without asking me first.
7. Stop on failure: If any check or step fails (such as Python < 3.11 or missing permissions), stop immediately and report the exact command output and fix option instead of improvising workarounds or bypassing checks.
8. Verify at the end: Run `spark selftest` and `spark doctor` after installation and report the exact results.
9. Final manual checklist: Finish with a short checklist of the steps I must perform manually (PATH update if needed, `spark setup`, `spark login google`, `spark workspace init`, and any optional system tools skipped).
```
<!-- AI_PROMPT_END -->

---

## What this prompt guarantees

- **No silent `sudo`:** System package installation always asks your permission first.
- **No blind `curl | sh`:** You review `install.sh` and `--dry-run` output before any packages or Ollama installer run.
- **Your accounts stay yours:** The assistant never opens personal sessions or asks for credentials.

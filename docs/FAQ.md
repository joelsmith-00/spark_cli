# Frequently Asked Questions (FAQ)

## Privacy & Local Processing

### Does Spark send my emails, notes, or files to any cloud server?
No. By default Spark uses your local **Ollama** server, local SQLite FTS5 file indexing, and local ChromaDB vectors. Emails, Classroom downloads, letters, and PDFs stay on your machine unless you intentionally opt into an optional external API key.

### Where does Spark save config, profiles, and logs?
All local runtime state lives outside repositories under `~/.spark/`:
- `~/.spark/config.toml` — settings (`model`, `fast_model`, `workspace`, `safety_mode`, UI preferences)
- `~/.spark/access.toml` — allowlisted filesystem folders
- `~/.spark/audit.jsonl` — secret-redacted action audit log
- `~/.spark/profiles/` — Playwright persistent browser sessions

User documents and downloaded materials live inside your **Spark workspace** (`~/Videos/spark` by default) or folders you allowlist.

---

## Installation & Platforms

### Which platforms are supported?
- **Ubuntu Linux:** Primary tested platform (including CPU-only ~6.6 GB RAM hardware).
- **macOS:** Best-effort support via Homebrew (`install.sh` detects `brew`).
- **Windows:** Supported only inside **WSL2 Ubuntu** (untested; see [docs/WINDOWS.md](WINDOWS.md)). No native Windows installer exists.

### How do I update or uninstall Spark CLI?
- **Update interactively:** Run `spark version --check` or `spark update` (inspects changelog and confirms before pulling/upgrading; never updates silently).
- **Uninstall cleanly:** Run `./install.sh --uninstall`. This removes only `~/.local/share/spark-cli` and `~/.local/bin/spark`, and asks separately before removing `~/.spark` or `~/Videos/spark`. Ollama models are left untouched.

---

## Troubleshooting

### 1. "Ollama not connected" or "model not found"
Start Ollama (`ollama serve`), then pull the recommended models for your RAM:
```bash
ollama pull qwen2.5:3b-instruct   # ~6–8 GB RAM laptops
ollama pull nomic-embed-text
```
Verify with `spark doctor` or `spark selftest`.

### 2. Local model feels slow during multi-step tasks
- Use structured recipes (`spark form`, `spark letter`, `spark classroom`, `spark fill-pdf`) which run deterministic steps instead of slow step-by-step agent inference.
- Set a smaller helper model in `~/.spark/config.toml`: `fast_model = "qwen2.5:1.5b-instruct"`.
- Benchmark local models via `spark perf --compare-models`.

### 3. Google Forms / Docs / Classroom overlay or profile lock
- If Chromium reports a locked profile, close any open Spark browser window or clean orphaned lock files after verifying no background job (`spark jobs`) is running.
- Google Workspace panels (Gemini help dialogs, tooltips) are dismissed automatically before steps; if login expires, run `spark login google` manually.

### 4. Canva blocks automated editing
Canva detects automated browsers and serves a challenge page. Spark refuses to bypass anti-bot challenges. Export your Canva template as `.pptx` (**Share > Download > Microsoft PowerPoint**) and run:
```bash
spark fill-template --template slides.pptx --content notes.txt
```

### 5. "Access denied — outside allowed roots"
Spark blocks file access outside `~/.spark/access.toml` and always denies sensitive directories (`.ssh`, `.aws`, `.gnupg`, `.config`, `/etc`). In interactive mode, Spark offers to add the parent folder of an existing file (`[y/n]`), or you can run `spark access add <folder>` explicitly.

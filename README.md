# Spark CLI

**A local-first, safety-first browser, document, file-index, and productivity assistant for your terminal.**

Spark CLI (`v1.1.0`) keeps private files, emails, and class notes strictly on your machine using **Ollama** local models (`qwen2.5:3b-instruct` / `7b` / `14b`) paired with Playwright automation and explicit human-in-the-loop safety gates.

- **Website:** Hosted via GitHub Pages from `site/` (`https://OWNER.github.io/spark_cli` — configure `REPO_URL` in [site/config.js](site/config.js))
- **Tested Platform:** Ubuntu Linux (~6 GB+ RAM for small local models); macOS best-effort; Windows via **WSL2** only (untested — [docs/WINDOWS.md](docs/WINDOWS.md))

---

## What You Get

- **Browser Agent & Interactive TUI:** Natural-language web tasks, persistent Playwright logins (`spark login`), ARIA/DOM snapshots, multi-turn chat (`spark chat`), and live dashboard (`spark`).
- **Google Forms & Docs:** Strict-JSON quiz/form builder (`spark form build`), CSV attendance forms, PDF-to-quiz, formal letters (`spark letter`), and guided two-column reference paper writing (`spark paper`).
- **Classroom & Notes:** Read-only course listing, filtered material downloads (`spark classroom download`), and local RAG study Q&A/summaries/quizzes (`spark notes`).
- **Gmail Read & Sequenced File Send:** Inbox search, local summarization, action item extraction, attachment download, and typed-confirmation attachment sending (`spark mail`).
- **Local File Index & Spark Workspace:** Allowlisted SQLite FTS5 file search (`spark where`, `spark ask-files`, `spark duplicates`) and organized workspace (`~/Videos/spark`) with inbox classification and undo (`spark workspace`).
- **Office & PDF Toolkit:** Non-destructive Word/Excel/PowerPoint tools (`spark office`), AcroForm/flat-form PDF filling + two-column paper layout cloning (`spark fill-pdf`), and presentation template filling (`spark fill-template`).
- **Background Jobs & Scheduler:** Multi-tab worker queue (`spark bg`, `spark jobs`, `spark pause|resume`) and safe cron schedules (`spark schedule`).
- **Local Fine-Tuning & Evals:** Privacy-audited opt-in synthetic dataset builder (`spark dataset`), Colab/Kaggle QLoRA kit (`spark train`), and offline mock benchmarks (`spark eval`).

---

## Quickstart (3 Commands)

```bash
git clone https://github.com/OWNER/spark_cli.git && cd spark_cli
./install.sh --dry-run && ./install.sh
spark selftest && spark setup
```

*(Replace `OWNER` with the repository handle configured in `pyproject.toml` / `site/config.js`.)*

---

## Installer Options (`install.sh`)

`install.sh` requires **Python >= 3.11** (prints OS install commands if missing — never installs Python silently), detects RAM to recommend Ollama models, creates a virtual environment at `~/.local/share/spark-cli/venv`, writes launcher `~/.local/bin/spark`, and logs to `~/.spark/install.log`.

| Flag | Behavior |
| :--- | :--- |
| `--dry-run` | Print OS, Python check, RAM tier, and install plan without modifying disk |
| `--yes`, `-y` | Accept non-privileged install steps without prompting (never runs `sudo` silently) |
| `--dir <path>` | Override installation directory (default: `~/.local/share/spark-cli`) |
| `--no-ollama` | Skip Ollama installation prompt and model pulls |
| `--no-optional` | Skip optional tools (`ffmpeg`, `libreoffice`, `tesseract`, `poppler`) |
| `--model <name>` | Override the recommended main Ollama model |
| `--uninstall` | Remove venv & launcher; asks separately before deleting `~/.spark` or workspace |

---

## Install with Your AI Assistant

Prefer an AI coding assistant (**Claude Code**, **Gemini CLI**, **GitHub Copilot CLI**, **Cursor**) to walk you through installation safely? Copy the guarded prompt in **[docs/INSTALL_WITH_AI.md](docs/INSTALL_WITH_AI.md)** (also published on the website under **Install with your AI assistant**). It instructs the agent to read `install.sh`, run `--dry-run` first, ask before any `sudo` or download, and never request passwords or perform website logins.

---

## The Spark Folder (`spark workspace`)

Organize files locally under `~/Videos/spark` instead of typing long paths:

```bash
spark workspace init          # Creates folders + README guides, allowlists root, indexes locally
spark workspace status        # Shows counts, sizes, newest files & index freshness
spark workspace sort          # Previews & moves files from inbox/ into matching folders
spark workspace undo          # Restores the last batch moved by sort
spark workspace watch         # Optional polling watcher (incremental local indexing only)
```

Folders created: `papers/`, `pdf/`, `docs/`, `sheets/`, `slides/`, `images/`, `videos/`, `audio/`, `notes/`, `mail/`, `downloads/`, `content/`, `outputs/`, and `inbox/`. Type `browse` at file prompts to pick from matching folders.

---

## Command Reference

| Command | Purpose |
| :--- | :--- |
| `spark` | Launch interactive terminal UI (supports `/help`, `/status`, `/workspace`, `@file`) |
| `spark "<task>"` | Run a browser or local-routed natural-language task |
| `spark setup` / `spark doctor` | Guided setup wizard / health check (Python, Playwright, Ollama, RAM, disk) |
| `spark selftest` / `spark perf` | Fast offline subsystem check / startup & inference benchmark |
| `spark login google` | Open a visible browser window to sign into your Google session |
| `spark form build ...` | Build Google Forms quizzes or structured forms |
| `spark letter ...` / `spark paper` | Draft formal letters / write formatted papers in Docs or local A4 DOCX/PDF |
| `spark fill-pdf` / `spark pdf-analyze` | Analyze PDFs and fill AcroForms, flat forms, or paper layouts |
| `spark classroom` / `spark notes` | List/download read-only Classroom files and study locally |
| `spark mail` | Search/read/explain Gmail locally; send attachments only with typed confirm |
| `spark where` / `spark index` | Search and manage your local SQLite FTS5 file index |
| `spark office` / `spark fill-template` | Local Word, Excel, PowerPoint, and PDF manipulation |
| `spark bg` / `spark jobs` | Queue, monitor, pause, resume, or cancel background tasks |
| `spark access` / `spark safety` / `spark stop` | Manage allowed folders, safety mode, audit logs, and emergency kill switch |
| `spark version --check` / `spark update` | Inspect latest GitHub release tag and changelog before confirming update |
| `spark audit-repo` | Audit repository tree and history for secrets, PII, or stray artifacts |

---

## Safety Guarantees

- **4-Tier Risk Policy:** `SAFE`, `CAUTION`, `DANGEROUS`, and `BLOCKED` actions enforced before execution.
- **No CAPTCHA or Bot-Block Evasion:** Always pauses for human completion (`wait_for_human`) or stops cleanly without stealth/fingerprinting/retry loops.
- **Allowlisted Paths Only:** Sensitive folders (`.ssh`, `.aws`, `.gnupg`, `.config`, `/etc`, `/`) and Spark source dirs are refused.
- **No Unattended Danger:** `schedule`, `replay`, and background jobs block emails, uploads, or destructive actions without human confirmation.
- **Privacy First:** Classroom, Gmail, letters, personal documents, and index data never leave the local machine or enter fine-tuning exports.

---

## Requirements & Honest Limits

- **OS:** Tested on Ubuntu Linux; macOS best-effort; Windows only inside WSL2 (untested — [docs/WINDOWS.md](docs/WINDOWS.md)).
- **Hardware:** Python 3.11+, ~6 GB+ RAM for small models (`qwen2.5:3b-instruct` fits ~6.6 GB CPU laptops, though multi-step LLM turns are slower without a GPU).
- **Websites:** External portals (Google Forms/Docs/Classroom/YouTube, Canva) change markup or block automation (Canva blocks automated browsers — export `.pptx` first). Follow each platform's terms using your own accounts. No warranty (MIT License).

---

## Troubleshooting

See **[docs/FAQ.md](docs/FAQ.md)** for fixes covering:
- **Ollama not running / model missing** (`ollama serve`, `ollama pull qwen2.5:3b-instruct`)
- **Model too slow** (`fast_model` setting, structured recipes, `spark perf --compare-models`)
- **Profile lock / browser already open** (`spark jobs`, closing orphaned browser tabs)
- **Google editor overlays & session expiry** (automatic overlay dismissal, `spark login google`)
- **Allowlist prompts** (parent-folder `[y/n]` confirmation, `spark access add|list|prune`)
- **Canva bot blocks** (using `spark fill-template --template file.pptx` instead)

---

## Documentation, Contributing & License

- [Architecture](docs/ARCHITECTURE.md) · [Project Structure](docs/PROJECT_STRUCTURE.md) · [Demo](docs/DEMO.md) · [FAQ](docs/FAQ.md) · [Windows WSL2](docs/WINDOWS.md)
- Contributions welcome — read [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md) before opening PRs.
- Released under the [MIT License](LICENSE).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/banner-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/banner-light.svg" />
    <img alt="Spark CLI — Local-first browser, document, file-index, and productivity assistant" src="docs/assets/banner.svg" width="900" />
  </picture>
</p>

<p align="center">
  <img src="docs/assets/badges/version.svg" alt="Version v1.1.0" />
  <img src="docs/assets/badges/python.svg" alt="Python 3.11+" />
  <img src="docs/assets/badges/license.svg" alt="MIT License" />
  <img src="docs/assets/badges/platform.svg" alt="Ubuntu, macOS, WSL2" />
  <img src="docs/assets/badges/local-ai.svg" alt="Local AI via Ollama" />
  <img src="docs/assets/badges/tests.svg" alt="377 offline tests passing" />
</p>

<p align="center">
  <strong>A local-first, safety-gated browser, document, PDF, file-index, and productivity assistant for your terminal.</strong><br/>
  Uses local <strong>Ollama</strong> models paired with Playwright automation and deterministic verification — private data never leaves your machine.
</p>

---

<p align="center">
  <img src="docs/assets/demo.svg" alt="Spark CLI animated interactive session demo" width="860" />
</p>

---

## Quickstart (3 Commands)

```bash
git clone https://github.com/OWNER/spark_cli.git && cd spark_cli
./install.sh --dry-run && ./install.sh
spark selftest && spark doctor && spark setup
spark login google   # optional: sign into your Google session in Chrome
```

*(Configure `OWNER` / `REPO_URL` in [site/config.js](site/config.js) and [pyproject.toml](pyproject.toml).)*

---

## How Spark Works

<p align="center">
  <img src="docs/assets/flow.svg" alt="Spark CLI architecture flow from TUI to router, safety gate, local engines, and verified outputs" width="880" />
</p>

Every request flows through explicit routing and deterministic verification ([docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)):
1. **Interactive TUI & Slash Commands** (`spark`) with `@path` allowlisted file picker, `/status`, `/logo`, `/perf`, `/jobs`, `/workspace`, and plain-English prompts.
2. **Router & 4-Tier Safety Policy** — routes structured workflows to dedicated verified recipes (`google-form`, `google-doc-letter`, `google-doc-paper`, `classroom-download`, `gmail-search`, `pdf-fill`, `fill-template`) and free-form tasks to the guarded agent loop.
3. **Local AI & Offline Tools** — Ollama runs all text planning, Q&A, form question drafting, and email/document grounding locally alongside PyMuPDF, `python-docx`, `python-pptx`, `openpyxl`, and SQLite FTS5.
4. **Verified Local Artifacts** — forms verify responder previews, letters & papers verify `.docx`/`.pdf` exports, AcroForms read back filled values, and created remote items are tracked in `spark cleanup list`.

---

## Key Features

| Area | What It Does | Entry Commands |
| :--- | :--- | :--- |
| **Interactive TUI & Chat** | Gradient logo, `@` index picker, `/` autocomplete, background warm-up, multi-turn local chat | `spark`, `spark chat`, `/status`, `/perf` |
| **Google Forms** | Strict-JSON quiz/form generation, quiz answer keys, CSV/PDF to form, responder preview check | `spark form build "..."`, `spark form` |
| **Formal Letters & Docs** | Leave/permission/resignation/bonafide drafting, recipient & natural-date parsing, `.docx` + `.pdf` export | `spark letter`, natural prompts (`write a leave letter...`) |
| **Guided Reference Paper** | Analyzes IEEE/two-column PDF or `.docx`, asks section-by-section content, preserves 1x1 blank figure frames + fidelity score | `spark paper`, `/paper --ref <file> --docs` |
| **Classroom & Notes** | Read-only class/classwork browsing, capped downloads, local RAG study summaries & quizzes | `spark classroom list`, `spark classroom download`, `spark notes` |
| **Gmail Read & Safe Send** | Local search translation, read-only mail explanation & action extraction, typed-confirmation attachment send | `spark mail`, `"explain the second mail"`, `spark mail send` |
| **Workspace & File Index** | Organized workspace (`~/Videos/spark`), inbox auto-sorting with `undo`, allowlisted SQLite FTS5 search | `spark workspace init`, `spark where`, `spark duplicates` |
| **PDF & Office Toolkit** | AcroForm/flat-form PDF fill + layout cloning, PPTX template filling, Word/Excel/PDF merge & split | `spark fill-pdf`, `spark pdf-analyze`, `spark fill-template`, `spark office` |
| **Multitasking & Cron** | Concurrent isolated-tab `/bg` workers, RAM/CPU caps, job pause/resume/cancel, safe schedules | `spark bg`, `spark jobs`, `spark schedule` |
| **Fine-Tuning & Evals** | Privacy-audited opt-in synthetic dataset builder, Colab/Kaggle QLoRA kit, mock benchmarks | `spark dataset`, `spark train`, `spark eval` |

Verification status across all 15 feature areas (78 offline mock prompts + live Google checks) is published transparently in **[docs/LIVE_TEST_RESULTS.md](docs/LIVE_TEST_RESULTS.md)**.

---

## Installer Options (`install.sh`)

`install.sh` requires **Python >= 3.11** (prints OS install commands if missing — never installs Python silently), detects system RAM to recommend appropriate Ollama models, creates a virtual environment at `~/.local/share/spark-cli/venv`, writes launcher `~/.local/bin/spark`, and logs to `~/.spark/install.log`.

| Flag | Behavior |
| :--- | :--- |
| `--dry-run` | Print OS, Python check, RAM tier, and install plan without changing disk |
| `--yes`, `-y` | Accept non-privileged install steps without prompting (never runs `sudo` silently) |
| `--dir <path>` | Override installation directory (default: `~/.local/share/spark-cli`) |
| `--no-ollama` | Skip Ollama installation prompt and model pulls |
| `--no-optional` | Skip optional tools (`ffmpeg`, `libreoffice`, `tesseract`, `poppler`) |
| `--model <name>` | Override the recommended main Ollama model |
| `--uninstall` | Remove venv & launcher; asks separately before deleting `~/.spark` or workspace |

### Install with Your AI Assistant

Prefer an AI coding assistant (**Claude Code**, **Gemini CLI**, **GitHub Copilot CLI**, **Cursor**) to run the installation safely? Copy the guarded prompt in **[docs/INSTALL_WITH_AI.md](docs/INSTALL_WITH_AI.md)** (also in `AGENTS.md` / `llms.txt`). It instructs the assistant to read `install.sh`, run `--dry-run` first, ask before any `sudo` or download, and never request passwords or perform website logins.

---

## Safety Guarantees

- **4-Tier Risk Policy ([SECURITY.md](SECURITY.md)):** Enforces `SAFE`, `CAUTION`, `DANGEROUS`, and `BLOCKED` gates before browser or filesystem execution.
- **No CAPTCHA or Bot-Block Evasion:** Always stops cleanly or pauses for human completion (`wait_for_human`) with zero stealth/fingerprinting/retry evasion.
- **Strict Allowlisted Paths:** Sensitive directories (`.ssh`, `.aws`, `.gnupg`, `.config`, `/etc`, `/`), hidden system paths, and Spark's own source tree are refused.
- **Read-Only Classroom & Mail Analysis:** Classroom downloads and email reading are strictly read-only; outgoing mail, YouTube publish, checkout/payment, and deletions never run unattended.
- **Audit Tooling:** Run `spark audit-repo` to scan tracked files and history before publishing, and `spark cleanup list` to review test items created in Google Drive/Forms.

---

## Requirements & Honest Limits

- **Operating System:** Tested on **Ubuntu Linux**; macOS best-effort; Windows supported only inside **WSL2** (untested — see [docs/WINDOWS.md](docs/WINDOWS.md)).
- **Hardware:** Python **3.11+**, **~6 GB+ RAM** for small local models (`qwen2.5:3b-instruct` runs on CPU-only laptops; multi-step browser reasoning takes ~15–90s per task without a GPU).
- **Third-Party Sites:** External websites (Google Forms/Docs/Classroom/YouTube, Canva) change markup or block automation (Canva blocks automated browsers — export `.pptx` from Canva and use `spark fill-template --template file.pptx`). Google Docs two-column exports can differ slightly from OOXML `<w:cols>` (Spark detects this and offers local DOCX build + Drive import). Use your own accounts and follow each site's terms.
- **License & Warranty:** Provided under the **MIT License** ([LICENSE](LICENSE)) without warranty.

---

## Documentation

- **[docs/LIVE_TEST_RESULTS.md](docs/LIVE_TEST_RESULTS.md)** — Stage 19B live & mock acceptance results across all 15 feature areas
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Component & safety flow diagram
- **[docs/PROJECT_STRUCTURE.md](docs/PROJECT_STRUCTURE.md)** — Repository layout guide
- **[docs/INSTALL_WITH_AI.md](docs/INSTALL_WITH_AI.md)** — Guarded AI-assistant installation prompt
- **[docs/WINDOWS.md](docs/WINDOWS.md)** — WSL2 instructions (untested)
- **[docs/FAQ.md](docs/FAQ.md)** — Common troubleshooting & performance tips
- **[CHANGELOG.md](CHANGELOG.md)** / **[CONTRIBUTING.md](CONTRIBUTING.md)** / **[SECURITY.md](SECURITY.md)**

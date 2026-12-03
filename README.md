# ⚡ Spark CLI

Autonomous Browser Agent CLI with Local-First Brain (Stage 2).

Spark CLI is an intelligent terminal-first agent capable of executing web automation, browser workflows, and interactive web tasks driven by local LLMs (Ollama) and local semantic search (ChromaDB). Spark works with **no API keys, no internet after setup, and no paid services**.

---

## 🚀 Installation & Guided Setup

Ensure you have Python 3.11+ installed. Run the automated installation script:

```bash
chmod +x install.sh
./install.sh
```

Activate the virtual environment:

```bash
source .venv/bin/activate
```

Run the guided setup to check hardware RAM and pull local models:

```bash
spark setup
```

---

## ⚙️ Configuration & Storage

Spark stores settings, knowledge vectors, and run data in `~/.spark/`:
- `~/.spark/config.toml`: Persistent settings (provider, model, embed_model, ollama_host, etc.)
- `~/.spark/rag/`: Persistent ChromaDB vector collections (`recipes`, `site_memory`, `documents`, `past_runs`)
- `~/.spark/runs/`: Task execution logs and artifact traces
- `~/.spark/profiles/`: Persistent browser profiles and sessions
- `~/.spark/memory/`: Long-term agent memory and learnings
- `~/.spark/plugins/`: Custom browser extensions and tools

Default settings:
- Provider: `ollama`
- Chat Model: `qwen2.5:3b-instruct` / `qwen2.5:7b-instruct` (based on system RAM)
- Embedding Model: `nomic-embed-text`
- Ollama Server: `http://localhost:11434`
- Cloud Fallbacks: `gemini`, `anthropic`, `openai` (optional)

---

## 🛠️ CLI Reference (Stage 2)

### 1. Environment Diagnostics
```bash
spark doctor
```
Checks Python, Playwright, Chromium, Ollama installation, server status, chat/embedding models, system RAM, and optional cloud fallbacks.

### 2. Guided Setup
```bash
spark setup
```
Analyzes available RAM, recommends an optimal model size (<8GB -> 3b, 8-16GB -> 7b, >16GB -> 14b), pulls models, and runs a diagnostic verification prompt.

### 3. Model Management (`spark models`)
```bash
# List installed local models and active model
spark models

# Pull a new model from Ollama
spark models pull qwen2.5:3b-instruct

# Set active default chat model
spark models use qwen2.5:3b-instruct

# Check RAM and recommend the best installed model
spark models recommend
```

### 4. Local RAG Knowledge Base (`spark rag`)
```bash
# Ingest documents (.txt, .md, .pdf, .docx, .csv)
spark rag add README.md
spark rag add ./docs/

# Semantic search across ingested documents
spark rag search "installation"

# View collections and record counts
spark rag list

# Clear a collection
spark rag clear documents
```

### 5. Ask with Citations (`spark ask`)
Answers user questions using local RAG chunks + local LLM, citing exact sources:
```bash
spark ask "how do I install Spark?"
```

### 6. Browser Task Runner (Default Command)
```bash
# Execute with target URL
spark https://forms.google.com "make a quiz form"

# Execute task directly
spark "search google for flights from SFO to NYC"
```

#### Global Flags
- `--headless` / `--show`: Run browser in headless or visible window mode.
- `--provider <name>`: LLM provider (e.g. `ollama`, `gemini`, `anthropic`, `openai`).
- `--model <name>`: Model identifier.
- `--max-steps <int>`: Maximum action steps allowed.
- `--yolo`: Autonomous execution without step confirmation.
- `--profile <name>`: Browser profile to use.
- `--out <path>`: Destination path for run outputs.
- `--verbose`: Enable detailed logging.
- `--dry-run`: Plan actions without executing browser mutations.
- `--no-fastpath`: Disable the two-phase form fast-path and run step-by-step.
- `--no-dashboard`: Disable the Rich Live terminal dashboard and print line-by-line steps.

### 7. Settings Management (`spark config`)
```bash
# View current settings
spark config

# Update a setting
spark config set model qwen2.5:3b-instruct
spark config set headless true
spark config set max_steps 50
```

> **--brain note:** Spark defaults to `qwen2.5:3b-instruct` for ~6 GB RAM machines, but with 6.6 GB RAM, `qwen2.5:7b-instruct` (Q4) may run slowly while being much more reliable on multi-step browser tasks. Inspect RAM and installed models anytime with `spark models recommend` and switch with `spark models use qwen2.5:7b-instruct` or `--model qwen2.5:7b-instruct`.

### 8. Run Logs (`spark runs`)
```bash
# List recent agent runs
spark runs

# Inspect step-by-step log for a run
spark runs show <run_id>
```

### 9. Safety System (`spark safety`, `spark access`, `spark audit`, `spark stop`)
- **4-tier Risk Classifier**: classifies every action (`SAFE`, `CAUTION`, `DANGEROUS`, `BLOCKED`) via [rules.yaml](file:///home/joel-smith/spark_cli/spark_cli/safety/rules.yaml). `BLOCKED` actions (passwords, OTPs, credit cards, `file://`/`javascript:`/`data:`/`chrome://`, executables `.exe`/`.sh`/etc., CAPTCHA solving, extension installs) are never executed even in `yolo` mode.
- **Safety Modes & Domain Policy (`~/.spark/safety.toml`)**:
  ```bash
  spark safety show
  spark safety mode <strict|normal|yolo>
  spark safety allow <domain>
  spark safety deny <domain>
  spark safety test
  ```
- **Secrets & Prompt-Injection Defence**: secret inputs trigger human handoff (`wait_for_human`), all run logs / RAG docs / audit records / dataset lines are redacted for tokens (`ghp_`, `sk-`, `AIza`, `Bearer ...`), card numbers, SSNs, emails, and phones, and untrusted web text is isolated in `<page>...</page>` with injection phrase stripping.
- **Path Allowlist (`~/.spark/access.toml`)**:
  ```bash
  spark access list
  spark access add <folder>
  spark access remove <folder>
  ```
  Resolves symlinks and `..`, restricts file uploads/downloads to allowed roots, and permanently blocks sensitive directories (`~/.ssh`, `~/.gnupg`, `~/.config`, `~/.aws`, `~/.spark/profiles`, `/etc`, `/proc`, `/sys`, `/boot`). Future file-delete support must move files to `~/.spark/trash`.
- **Audit Log & Kill Switch**:
  ```bash
  spark audit --last 20 --risk dangerous
  spark stop         # Creates ~/.spark/STOP so running agents halt cleanly
  spark stop --clear # Removes the kill switch
  ```

### 10. Live Dashboard
In an interactive TTY (unless `--no-dashboard` is passed), Spark renders an in-place Rich `Live` dashboard with elapsed clock, sub-goal progress (`✔`/`▶`/`○`), last 8 actions, short model thought, token/timing stats bar, and automatic pause/resume around confirmations and human handoffs.

### 11. Recipes
Spark recipes combine deterministic browser steps (`Step` with retries, ARIA/label locators, `progress.json` checkpoints, and targeted Stage 5 agent fallback) with strict-JSON content generation so small local models stay reliable.

```bash
# List built-in and ~/.spark/recipes/*.yaml recipes
spark recipes

# Run a recipe directly (skip prompt with --yes)
spark recipe run page-summarizer --arg url=https://example.com --yes

# Validate a user YAML recipe before running
spark recipe validate ~/.spark/recipes/my_recipe.yaml

# Natural-language routing (bypass with --no-recipe)
spark "summarize this page https://example.com" --yes
spark "summarize this page https://example.com" --no-recipe

# List saved outputs generated under ~/.spark/outputs
spark outputs
```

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

Built-in recipes:
- `page-summarizer` — Extract page text and save 5 bullets + 1-sentence takeaway markdown in `~/.spark/outputs/summaries/`.
- `google-form` — Generate questions in batches of 5 JSON items and build Google Forms/Quizzes deterministically.
- `attendance-form` — Build class attendance forms (`Name`, `Register Number`, `Department`, `Date`, `Present/Absent`).
- `quiz-from-pdf` — Enforce Stage 6 path allowlist, ingest `.pdf`/`.docx`/`.txt` with Stage 2 RAG, and generate grounded quizzes.
- `data-scraper` — Detect HTML tables or repeated lists and export CSV + JSON under `~/.spark/outputs/data/`.

```bash
spark recipes
spark recipe run page-summarizer --arg url=https://example.com --yes
spark recipe run attendance-form --arg class_name="CSE-A" --arg date="2026-12-03" --yes
spark recipe run quiz-from-pdf --file ~/Downloads/notes.pdf --arg questions=5 --yes
spark recipe run data-scraper --arg url=https://example.com/table --yes
spark recipe resume <run_id>
spark outputs
```

Natural-language prompts route automatically (e.g. `spark "create a google form with 10 MCQs on python"`). Pass `--no-recipe` to force the generic Stage 5 agent loop instead.

### 12. Google Forms (`spark form`, `spark form-draft`, `/form`)
Use `spark form` as a shortcut for `google-form`, or `spark form-draft` to inspect and save the validated JSON draft without opening Chrome:

```bash
# 1. Draft & inspect quiz JSON offline (saves ~/.spark/outputs/forms/form_spec.json)
spark form-draft "Python basics" --questions 5 --type mcq --quiz --email

# 2. Build a live Google Quiz, copy share link, and verify preview in a new tab
spark form "Python basics" --questions 5 --type mcq --quiz --email --copy --yes

# 3. Interactive REPL shortcut
spark
> /form "Python basics" --questions 5 --type mcq --quiz --yes
```

Safety & reliability guarantees:
- **No sharing modifications**: Spark recipes NEVER change sharing permissions, add collaborators, or send invites (`BLOCKED` by policy).
- **Batched JSON + validation**: Generates up to 30 questions in batches of 5, deduplicates stems, verifies 1 valid answer per quiz MCQ, and lets you edit JSON in `$EDITOR` at `[y/n/edit]`.
- **Preview verification & crash resume**: Checks the published `/viewform` question count & titles in a new tab without submitting, and saves per-question checkpoints to `progress.json` for `spark recipe resume <run_id>`.

### 13. Writing Your Own YAML Recipe
Drop a `.yaml` file into `~/.spark/recipes/` and validate it before running:

```yaml
name: hn-headlines
description: Extract top Hacker News headlines
keywords: ["hacker news", "hn headlines"]
inputs:
  - name: url
    type: str
    default: "https://news.ycombinator.com"
steps:
  - name: Open site
    action: goto
    url: "{url}"
  - name: Extract page text
    action: extract
    what: text
```

```bash
spark recipe validate ~/.spark/recipes/hn-headlines.yaml
spark recipe run hn-headlines --yes
```

### 14. File Access, Safety & Trash (Stage 7.5A)
All local file operations go through Spark's Stage 6 path allowlist (`~/.spark/access.toml`):

```bash
spark access list
spark access add ~/Downloads
spark access remove ~/Downloads
```

- **Protected folders always denied:** `~/.ssh`, `~/.gnupg`, `~/.config`, `~/.aws`, `~/.spark/profiles`, `/etc`, `/proc`, `/sys`, and `/boot` are always blocked even if an ancestor directory is allowlisted. Symlinks and `..` segments are canonicalized before checking.
- **File commands & `/files` slash command:**
  - `spark files ls <path>`
  - `spark files find <path> --ext mp4 --min-size 10MB`
  - `spark files info <path>` (reads size, MIME type, modified timestamp, and video duration via `ffprobe` when installed)
  - `spark files read <path>`
  - Natural language routing: `spark "list the pdf files in ~/Downloads"`
- **No permanent deletes (Spark Trash):** Calling `spark files trash <path>` (or agent `fs_trash`, classified `DANGEROUS`) moves files into `~/.spark/trash/<YYYY-MM-DD>/` with a `manifest.json` index. Any overwrite asks confirmation first, and operations touching more than 3 files show a preview table before prompting.

```bash
spark files trash ~/Downloads/old.mp4
spark files trash-list
spark files restore <trash_id>
```

### 15. Resumable Job Queue Engine (Stage 7.5B)
Long multi-item batches run strictly one item at a time inside persistent queues stored atomically at `~/.spark/queues/<queue_id>/queue.json`:

- Features per-job retries with exponential backoff (default `max_retries=2`), per-job timeout, stop-on-N consecutive failures (`default=3`), kill-switch checks (`~/.spark/STOP`) between jobs, crash-safe resume (never repeating `done` jobs), and a live `QUEUE` progress table (`item 3/12 ▶ uploading`, `done`, `failed`, `ETA`).

```bash
spark queue list
spark queue show <queue_id>
spark queue resume <queue_id>
spark queue retry-failed <queue_id>
spark queue cancel <queue_id>
```

### 16. YouTube Bulk Upload (`youtube-upload`, Stage 7.5C)
Batch-upload videos deterministically via YouTube Studio (`https://studio.youtube.com/?hl=en`) on top of the resumable job queue:

```bash
# Friendly shortcut alias:
spark upload-youtube ~/Videos/YouTube --visibility private --made-for-kids no --limit 3

# Natural-language routing (always asks confirmation and made-for-kids when omitted):
spark "upload all videos in ~/Videos/YouTube to youtube"
```

- **Mandatory `--made-for-kids yes|no`:** Has NO automatic default and is never guessed by the LLM. If omitted, Spark asks in the terminal before starting.
- **Visibility safety:** Defaults strictly to `private`. Passing `--visibility public` triggers a per-run `DANGEROUS` confirmation prompt. Spark never alters channel settings, monetization, or comments settings, never deletes videos, and skips already-uploaded files tracked by SHA-256 hash.
- **Automatic stop conditions:** Immediately halts the whole queue on daily upload limits, channel/phone verification requirements, CAPTCHA, policy/copyright blocks, or `"Upload failed"` twice on a video; prompts human handoff on login/2FA screens.
- **Outputs:** Saves `file,title,visibility,url,status` rows to `~/.spark/outputs/youtube/<YYYY-MM-DD>.csv`.
- **Privacy & live smoke test:** Never commit real channel names, account emails, videos, or debug screenshots (`~/.spark/debug/`). To run an isolated live smoke test with a generated 3-second dummy video (`Spark Test - Delete Me`), install `ffmpeg` and run:
  ```bash
  SPARK_LIVE_TEST=1 spark upload-youtube --test --show
  ```

### 17. Allowlisted Apps (`spark apps`, Stage 7.5D)
Desktop launching (`open_path`, `open_app`) only uses `xdg-open` and `gtk-launch` with `shell=False` against `~/.spark/apps.toml` (defaults: `browser`, `file_manager`, `text_editor`) and `~/.spark/access.toml`. There is intentionally NO arbitrary shell or `run-command` tool.

```bash
spark apps list
spark apps open file_manager
spark apps open-path ~/Downloads
```

### 18. Persistent Multi-Turn Chat (`spark chat`, Stage 8A)
Keep one browser session open across follow-up instructions without losing page or form state:

```bash
spark chat https://example.com --show
spark chats
spark chat --resume <chat_id>
```

- Maintains a bounded redacted summary (`<= 600` tokens) plus the last 6 turns under `~/.spark/chats/<chat_id>/` (secrets are never stored).
- Built-in chat slash commands: `/snap`, `/url`, `/tabs`, `/back`, `/undo-note`, `/plan`, `/save <name>` (exports a YAML recipe to `~/.spark/recipes/`), `/new-tab <url>`, `/close`, `/exit`. Press `Ctrl+C` during a turn to cancel only that turn while keeping the browser open.

### 19. Batch Mode (`spark batch`, Stage 8B)
Run a `.txt` list of tasks or `.csv` rows sequentially on top of the resumable job queue:

```bash
spark batch tasks.txt --yes --stop-on-error
spark batch tasks.csv --map task=prompt,url=website --yes
spark batch resume <queue_id>
```

- Shows a preview table and asks confirmation before starting unless `--yes` is passed; resumes pending tasks after failures or `Ctrl+C`.

### 20. History Filters, Safe Replay, and HTML Reports (Stage 8B)
Filter run logs, export Markdown/JSON transcripts, dry-run/replay safe actions, and generate single-file offline HTML reports:

```bash
spark runs --failed --since 7d --search form
spark runs export <run_id> --format md --out run.md
spark replay <run_id> --dry-run
spark report <run_id> --open
spark report --batch <queue_id>
```

- `spark replay` passes every action through the Stage 6 safety gate and never replays redacted/secret inputs.
- HTML reports (`~/.spark/reports/`) are completely self-contained (inline CSS/JS, downscaled base64 step thumbnails, audit log table, zero external CDNs). Enable automatic report generation via `auto_report = true` in `~/.spark/config.toml`.

### 21. Unattended Scheduler (`spark schedule`, Stage 8C)
Run recurring tasks cleanly on cron expressions stored in `~/.spark/schedule.toml`:

```bash
spark schedule add "0 9 * * *" https://example.com "summarize page"
spark schedule list
spark schedule show <id>
spark schedule pause <id>
spark schedule resume <id>
spark schedule run-now <id>
spark schedule install      # adds cron tick entry cleanly
spark schedule uninstall
```

- Always runs in unattended `strict` safety mode (never prompts blindly): unapproved `CAUTION` actions, all `DANGEROUS`/`BLOCKED` actions, and login/2FA/CAPTCHA screens halt cleanly with status `needs_human` and trigger a notification.
- Enforces `~/.spark/STOP` and per-schedule lockfiles to prevent overlapping runs.

### 22. Notifications (`spark notify`, Stage 8C)
Desktop alerts (`notify-send`, degrading gracefully on headless hosts) and optional Telegram webhook notifications:

```bash
spark notify test
# Optional Telegram (token stays strictly in env var, never saved to config or logs):
export SPARK_TELEGRAM_BOT_TOKEN="..."
export SPARK_TELEGRAM_CHAT_ID="..."
```

- Automatically notifies when a run exceeds 60 seconds, completes a batch, or triggers an unattended `needs_human` halt.

### 23. Hash-Approved Plugins (`spark plugins`, Stage 8C)
Extend Spark with custom recipes and actions stored in `~/.spark/plugins/`:

```bash
spark plugins new demo
spark plugins list
spark plugins enable demo
spark plugins disable demo
```

- All plugins are **disabled by default**. Enabling records the SHA-256 hash of the plugin file; any later modification auto-disables the plugin cleanly on load.
- Plugins cannot override Stage 6 safety policies or register shell/command execution tools; custom plugin actions go through the risk classifier defaulting to `CAUTION`.

### 24. Documents and Letters (Stage 8D)
Generate formal letters and structured documents using local sender templates + strict JSON body fill-ins, interactive approval (`[y]` approve, `[e]` `$EDITOR`, `[r]` rewrite, `[n]` cancel), and Google Docs creation or local A4 `.docx`/PDF export.

#### Profile setup (local-only, never logged/indexed)
```bash
spark profile setup
spark profile show
spark profile edit
```
Sender details live strictly inside `~/.spark/user_profile.yaml` and are masked out of run logs and RAG memory. Never invented when missing — Spark asks only for missing fields.

#### Examples: letters, notices, minutes, outlines
```bash
# Formal leave, permission, and resignation letters (Google Docs default + .docx/.pdf download):
spark letter "write a leave letter to my manager for 12 December because of a family event"
spark letter "write a permission letter to my director to attend a conference tomorrow" --local
spark letter-draft "write a resignation letter to my manager leaving on 31 December"

# Natural-language routing also covers letters and document recipes:
spark "write a notice about the annual sports day"
spark "meeting minutes for Q4 planning review"
spark "write a report outline for our migration project"
```

- **Google Docs vs `--local`:** By default, documents open `https://docs.new/?hl=en`, type via real keyboard events, apply minimal formatting, wait for `"Saved to Drive"`, download `.docx`/`.pdf` into an allowlisted folder (default `~/Documents/SparkLetters`), and verify `.docx` text against your approved draft with `python-docx`. Use `--local` (suggested automatically if Docs fails twice) to render A4 1-inch margin single-spaced `.docx` and PDF (via LibreOffice headless / reportlab) directly on disk without opening a browser.
- **Safety & Privacy:** Spark **never** opens the Share dialog, adds collaborators, or emails documents. Downloads go only to allowlisted paths, and `spark outputs` lists saved drafts and exported files. Slash command `/letter` is also available in both interactive mode (`spark`) and persistent chat (`spark chat`).

### 25. File index and finding files (Stage 8I)
Search your local allowlisted folders using an incremental SQLite FTS5 index (`~/.spark/index/index.db`) with filename matching, `bm25` content ranking, and optional Stage 2 embedding rerank on the top 20 candidates.

```bash
# Build/update the local index incrementally over allowlisted roots (or a specific root):
spark index build
spark index build --path ./downloads
spark index status
spark index exclude add "*.secret"
spark index exclude list
spark index clear

# Find files, answer questions, inspect recent changes, duplicates, and folders:
spark where "resume"
spark ask-files "which file mentions exam timetable"
spark recent --days 7 --ext pdf
spark duplicates
spark folder-summary ./downloads

# Natural-language routing also works directly:
spark "where is my resume"
spark "which file mentions exam timetable"
spark "what did I download today"
spark "biggest videos"
spark "find duplicates"
spark "what's in ./downloads"
spark "explain ./downloads/report.pdf"
```

- **Privacy & Security:** Everything stays strictly local inside `~/.spark/index/index.db` — file contents and the index are never sent to cloud providers, never committed, and never written to audit logs or the fine-tuning dataset.
- **Allowlist & Exclusions:** Scanning only walks allowlisted roots (`spark access list`) and always blocks protected folders (`~/.ssh`, `~/.gnupg`, `~/.config`, `~/.aws`, `~/.spark/profiles`, `/etc`, `/proc`, `/sys`, `/boot`). Hidden files/folders, `.env*`, `*.pem`, `*.key`, `id_rsa*`, `*.kdbx`, password/credential-looking names, `node_modules`, `.git`, `.venv`, `__pycache__`, and browser profiles never have their content indexed (non-hidden excluded files are indexed by name only).
- Every answer prints full absolute file paths in a Rich table plus an `"Open folder? [y/n]"` prompt backed by `~/.spark/apps.toml`. Slash commands `/index`, `/where`, `/ask-files`, `/recent`, `/duplicates`, and `/folder-summary` are available in interactive mode (and `/where` in `spark chat`).

### 26. Office and PDF tools (Stage 8E)
Create, edit, clean, convert, merge, and summarize Word, Excel, PowerPoint, and PDF documents completely offline with Stage 6 allowlist enforcement and non-destructive outputs.

```bash
# Word (.docx)
spark office word replace report.docx --find "2025" --replace "2026"
spark office word fill template.docx --data fields.json
spark office word merge part1.docx part2.docx --out combined.docx

# Excel (.xlsx / .csv) — formulas are preserved on every edit
spark office excel from-csv data.csv
spark office excel summarize budget.xlsx
spark office excel clean messy.xlsx

# PowerPoint (.pptx) & PDF & Conversion
spark office pptx build outline.json
spark office pdf merge a.pdf b.pdf --out merged.pdf
spark office pdf split combined.pdf --ranges 1-2,3-4
spark office pdf extract combined.pdf --pages 1,3
spark office pdf rotate doc.pdf --degrees 90
spark office pdf watermark doc.pdf --text "DRAFT"
spark office pdf to-text doc.pdf
spark office convert report.docx --to pdf

# AI-assisted local Office recipes (with approval screens & forced JSON):
spark recipe run summarize-document --input file=./downloads/report.pdf
spark recipe run make-slides --input topic="Local AI Architecture"
spark recipe run excel-from-text --input text="Item,Qty\nPen,10"
spark recipe run fix-document --input file=./downloads/draft.docx
```

- **Non-destructive by default:** Edits always write a NEW copy (e.g., `<name>-edited.docx`, `<name>-cleaned.xlsx`, `<name>-watermarked.pdf`) in the same folder or `--out`, leaving originals untouched. Pass `--dry-run` on any `spark office` command to preview changes before writing.
- **Name Resolution Confirmation:** When you give a short name instead of a path (e.g. `"summarize my resume"`), Spark resolves it through the local index and confirms the full absolute path before acting.

### 27. Letters from a template (Stage 8E-3)
Build formatted papers, reports, and template-driven letters from an existing `.docx`/`.dotx` reference template or PDF structural guide (`doc-from-reference`), keeping the original untouched and mapping content via local strict JSON without inventing text or citations.

```bash
spark paper-from-template --template ./templates/paper_template.dotx --content ./draft.md
spark paper-from-template --template ./templates/paper_ref.pdf --content ./notes.txt --polish --out ./paper.docx
```

- **Exact vs. PDF Approximation:** `.docx`/`.dotx` references preserve the template's exact styles (`Title`, `Abstract`, headings, captions, references). PDF references extract structural layout (headings, margins, estimated fonts, column count) into a fresh `.docx` and warn clearly that PDF structures are approximations.
- **No Hallucinations:** Missing sections remain marked placeholders, equations stay marked as placeholders, and incomplete citations are flagged for you rather than fabricated.
- **Privacy & Safety:** Both template and content folders must be allowlisted (`spark access add <folder>`), and outputs always write a NEW file next to the content file or at `--out`.

### 28. Google Classroom (Stage 8F-1)
Read-only downloader for course materials, assignments' teacher attachments, and announcements from Google Classroom (`https://classroom.google.com/?hl=en`).

```bash
spark classroom list
spark classroom download "OS 202" --topic "Unit 1" --since 2026-08-01 --kinds notes,slides,pdf,docs,sheets
spark classroom download "OS 202" --pdf   # also export Docs/Slides/Sheets to PDF
```

- **Strictly Read-Only:** Spark **never** posts comments, turns in assignments, unenrolls, or modifies anything in Google Classroom.
- **Safety & Privacy:** All downloads go only into allowlisted folders (default `~/Documents/Classroom/<Class>/<Topic>/` after one confirmation). YouTube/web links are saved to `links.md` per topic rather than downloaded; executables are blocked; downloads are never executed. Course posts are treated as untrusted text (Stage 6 prompt-injection defence), and course/user details stay strictly out of git and logs.

### 29. Class notes (Stage 8F-2)
Index downloaded course folders into isolated local ChromaDB collections (`notes_<class_slug>`) and ask questions, generate revision summaries, or create practice quizzes with citations (`[filename, p. N]` / `[filename, chunk N]`).

```bash
spark notes add "OS 202" ./Documents/Classroom/OS_202
spark notes ask "OS 202" "how does virtual memory paging work?"
spark notes summarize "OS 202" --topic "Unit 1" --out ./summaries/os_unit1.md
spark notes quiz "OS 202" --count 5 --difficulty medium --pdf
spark notes list
spark notes remove "OS 202"
```

- **Privacy & Local-First:** All note indexing and QA run on your local Ollama model and local embeddings inside `~/.spark/notes/`. File contents are never sent to cloud providers, never mixed across classes, and never written to the fine-tuning dataset or run logs. Prompt-injection payloads inside notes are stripped and treated as untrusted data.

### 30. Gmail: search and explain (Stage 8G-1)
Search your Gmail read-only via natural-language queries, inspect messages locally with quote/signature collapsing, extract action items and deadlines, safely download non-executable attachments, and draft terminal-only reply text.

```bash
spark mail search "unread mails about exam timetable from this week"
spark mail open 1
spark mail actions --since 7d
spark mail attachments 1 --download --dest ~/Documents/MailAttachments
spark mail draft-reply 1 --points "confirming Monday seating slot"
```

- **Strictly Read-Only:** Search, open, actions, attachments, and `draft-reply` block any mutating verb (never send, reply, forward, delete, archive, or label). `draft-reply` prints only to your terminal without opening Compose.
- **Privacy & Safety:** Mail subjects and bodies are processed locally in memory, treated as untrusted data (prompt-injection defence strips injected instructions), and **never** written to disk, RAG memory, logs, or git. Attachments download only into allowlisted folders (`~/Documents/MailAttachments`), with executables blocked.

### 31. Gmail: sending files (safety rules, limits) (Stage 8G-2)
Send files one by one (or bundled per recipient) via Gmail Compose with mandatory preview, exact typed confirmation, compose-field read-back verification, duplicate protection, and circuit breakers.

```bash
spark mail send-files ./packets --to recipient@example.com --dry-run
spark mail send-files ./packets --to recipient@example.com --draft
spark mail send-files ./packets --map ./recipients.csv --subject-template "Submission: {filename}"
spark mail send-files ./packets --to recipient@example.com --bundle
SPARK_LIVE_TEST=1 SPARK_TEST_EMAIL=you@example.com spark mail send-files --test --show
```

- **Strict Safety Rules:**
  - `DANGEROUS` risk level: **every run** prints the full preview (`file`, `size`, `recipient`, `subject`, body preview) and requires typing the exact email count (`Send N emails? type the number N to confirm`).
  - **Never unattended:** Blocked completely in `schedule`, `replay`, `--yolo`, `safety_mode=yolo`, and `SPARK_UNATTENDED=1`.
  - **Recipient & File Caps:** Addresses come strictly from `--to` or `--map` CSV (syntax-validated, never invented); capped at **25 distinct recipients** unless `--max-recipients N` is passed; capped at **25 MB per mail**; executables, hidden dotfiles, and excluded paths are blocked/skipped.
  - **Verification, Pauses & Circuit Breakers:** Reads back `To`, `CC`, `BCC`, `Subject`, `Message Body`, and attached filename(s) inside Compose before clicking Send (`Save Draft` for `--draft`), pauses 5–10s between emails, tracks `(sha256, recipient)` dedupe in `~/.spark/outputs/mail/sent_history.json` (override with `--allow-resend`), and halts the entire queue immediately on daily sending limits, CAPTCHA, `"couldn't send"`, `~/.spark/STOP`, or 2 consecutive failures.
- **Privacy & Logs:** Result summaries (`file, recipient, status`) are written to `~/.spark/outputs/mail/<date>.csv` **without** mail body content. Audit logs record `DANGEROUS` send events without mail content.

### 32. Presentation templates and Canva (`fill-template`, Stage 8E-4)
Fill an existing presentation template with your content in local `.pptx` mode (recommended & default).

```bash
# Default local .pptx mode (safe, fast, preserves template fonts/colors/layouts):
spark fill-template --template ./templates/deck.pptx --content ./notes.docx --out ./filled_deck.pptx
spark fill-template --template ./templates/deck.pptx --text "Slide 1 notes..."

# Unsupported live browser mode (blocked by Canva's anti-bot challenge):
# Export first from Canva: Share > Download > Microsoft PowerPoint (.pptx)
```

- **Local `.pptx` Mode (Default):** Inspects layouts, placeholders, text boxes, character limits derived from box dimensions and font size, pictures, and notes. Uses one forced-JSON local model call without inventing facts, duplicates closest layouts when content exceeds slides, asks before removing spare unused slides, clears template sample text, and writes a new `.pptx` leaving the original untouched.
- **Canva URL Default Guidance:** Passing a Canva URL defaults to `--mode pptx` and tells you: export your design from Canva (`Share > Download > Microsoft PowerPoint .pptx`) and run `spark fill-template --template <file.pptx> --content <your notes>`.
- **`--mode canva-live` (`unsupported: blocked by Canva`):** Canva blocks automated browsers with an anti-bot challenge page (`"We'll have you designing again soon"` / `RayID`). Spark never attempts to bypass bot protections; if encountered, it stops immediately without retrying, saves one debug screenshot to `~/.spark/debug/`, and directs you to `.pptx` mode.
- **Known Limitations & Caution:**
  - **Flattened text / images:** Rasterized headings or image-based boxes cannot be edited programmatically and are flagged cleanly.
  - **Custom fonts:** Proprietary fonts not installed locally may render differently; missing system fonts are reported on the approval screen.
  - **Premium elements:** Pro/premium canvas elements are skipped rather than unlocked or purchased.
  - **Terms-of-Service Caution:** Use only on designs you own and always export to `.pptx` locally rather than automating Canva's web editor (`canva-live` is unsupported: blocked by Canva).
  - **Privacy:** Canva design URLs are treated as private runtime inputs, are never written into committed repo files or logs, and live test URLs come solely from `SPARK_TEST_CANVA_URL`.

### 33. Free GPU LoRA Training on Google Colab / Kaggle (Stage 9B)
Because Spark runs comfortably on laptops without dedicated GPUs (~6.6 GB RAM), QLoRA fine-tuning is packaged cleanly for free T4 GPUs in Google Colab or Kaggle (~15 GB VRAM). **Never run actual LoRA training on CPU here.**

- **Step 1 — Pack a private bundle:** `spark train pack` audits your dataset and saves a single archive inside `~/.spark/train/spark_train_bundle_<timestamp>.zip` containing `train.jsonl`, `val.jsonl`, `dataset_card.md`, `train_lora.py`, `export_gguf.py`, `requirements.txt`, and `colab_train.ipynb`.
- **Step 2 — Train on Colab/Kaggle GPU:**
  1. Open Colab (or Kaggle), select **Runtime > Change runtime type > T4 GPU**, and upload `colab_train.ipynb`.
  2. Upload your bundle zip from `~/.spark/train/`.
  3. Select base size (`Qwen2.5-1.5B-Instruct`, `3B` default, or `7B`; 4-bit QLoRA defaults: `r=16`, `alpha=32`, `dropout=0.05`, attention+MLP targets, `lr=2e-4`, 1–3 epochs, `max_seq_len=4096`, gradient checkpointing, assistant-only loss).
  4. **Expected timing & limits:** ~15–35 minutes on a free T4 for ~2,000 examples; stay within free-tier session timeouts (~2–4h) and T4 15 GB VRAM (7B fits tight with batch 1 + seq 4096).
- **Step 3 — Export GGUF (`Q4_K_M`) & import into Ollama:** The notebook clones `llama.cpp`, merges the LoRA adapter, converts & quantizes to `spark-tuned-q4_k_m.gguf`, and generates an Ollama `Modelfile` using Qwen's `<|im_start|>` template. Download `spark-tuned-gguf.zip`, extract it, and run locally:
  ```bash
  ollama create spark-tuned -f Modelfile
  # Or using Spark's importer (Stage 9C):
  spark models import-gguf ./spark-tuned-q4_k_m.gguf --name spark-tuned
  ```
- **Privacy Guarantee:** Never upload your dataset anywhere except your own private Colab/Kaggle session, and never commit datasets, weights, or checkpoints (`.gitignore` excludes `dataset/`, `*.gguf`, `*.safetensors`, `outputs/`, `checkpoints/`).

### 34. Fine-tuning your own Spark model (End-to-End Stage 9)
Complete local workflow for training, evaluating, importing, and safely rolling out a QLoRA-tuned Spark browser/recipe model:

1. **Collect runs:** Run allowed public/mock-safe tasks (`page-summarizer`, `data-scraper`, `google-form`). Private sources (`gmail`, `classroom`, `notes`, `letter`, `canva`, `index`, `user_profile`) are permanently excluded.
2. **Include runs explicitly (opt-in):**
   ```bash
   spark dataset include <run_id>
   spark dataset exclude <run_id>
   spark dataset stats
   ```
3. **Build & audit dataset:** Generates Qwen-format JSONL (`train.jsonl`, `val.jsonl`, `content_train.jsonl`, `content_val.jsonl`), applies quality & per-action caps, produces `dataset_card.md`, and fails automatically if any email, phone number, token, profile term, or `~/.spark/dataset_blocklist.txt` string remains:
   ```bash
   spark dataset build
   spark dataset audit
   ```
4. **Pack & validate:** Creates `~/.spark/train/spark_train_bundle_<stamp>.zip` and runs a fast offline schema check:
   ```bash
   spark train dry-run
   spark train pack
   ```
5. **Train on Google Colab / Kaggle GPU:** Upload `colab_train.ipynb` and your bundle zip to a T4 GPU session, train the QLoRA adapter, export `spark-tuned-q4_k_m.gguf` + `Modelfile`, and download `spark-tuned-gguf.zip`.
6. **Import into Ollama & evaluate against your baseline:**
   ```bash
   spark models import-gguf ./spark-tuned-q4_k_m.gguf --name spark-tuned
   spark eval run --model qwen2.5:3b-instruct --suite basic
   spark eval run --model spark-tuned --suite basic
   spark eval compare qwen2.5:3b-instruct spark-tuned
   ```
7. **Switch safely (with regression guard & rollback):**
   ```bash
   spark models use spark-tuned        # Automatically checks eval; reverts if >5 pts drop unless --force
   spark models use previous           # Instant rollback to previous default model
   ```

### 35. Troubleshooting
- **Google Docs / Forms / Classroom / Gmail / YouTube Studio opens a sign-in screen**: Run `spark login google` in a visible window (`--show` is default for login) so Google cookies are saved in `~/.spark/profiles/default`, then retry.
- **Google Docs typing/download fails repeatedly**: Re-run with `--local` to generate crisp A4 `.docx` and PDF offline without Google Docs, or inspect `~/.spark/debug/8d2/`.
- **Local `--local` creates `.docx` without `.pdf`**: Install LibreOffice (`sudo apt install libreoffice -y`) or `reportlab` for PDF conversion.
- **File, attachment, or download folder denied (`outside allowed roots`)**: Add the folder with `spark access add <folder>`.
- **`spark classroom download` hits disabled Drive download or external link**: External/YouTube links are written to `links.md`; restricted Drive files are logged as failed/skipped without blocking the rest of the queue.
- **`spark mail send-files` refuses `--yolo` / `schedule` / `replay` or stops mid-queue**: `gmail-send-files` intentionally forbids unattended execution. If a batch stopped on limit, CAPTCHA, or `~/.spark/STOP`, inspect `~/.spark/outputs/mail/<date>.csv`, fix the cause or wait for Gmail quota reset, and use `spark queue resume <queue_id>` interactively (typed confirmation is still required).
- **`spark notes ask` reports no indexed notes**: Run `spark notes add "<Class>" <downloaded_folder>` first.
- **`--test` reports missing `ffmpeg`**: Install with `sudo apt update && sudo apt install ffmpeg -y`.
- **Queue stopped mid-batch**: Check `spark queue show <queue_id>` for errors or check whether `~/.spark/STOP` exists (`spark stop --clear`), then run `spark queue resume <queue_id>` or `spark queue retry-failed <queue_id>`.
- **`quiz-from-pdf` denies file access**: Add the document's parent folder with `spark access add <folder>` before running.
- **Form build interrupted mid-way**: Copy the run ID from `~/.spark/runs/` (`spark runs`) and resume cleanly with `spark recipe resume <run_id>` without duplicating completed questions.
- **Force generic loop instead of a recipe**: Pass `--no-recipe` on `spark "<task>" --no-recipe`.
- **Disable Rich Live TUI in logs/CI**: Pass `--no-dashboard` or `NO_COLOR=1`.

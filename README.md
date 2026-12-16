# Spark CLI

**A local-first autonomous browser, document, file-index, and fine-tuning assistant — built around strict human-in-the-loop safety gates.**

Spark CLI (`v1.0.0`) runs locally on Linux laptops (~6.6 GB+ RAM with Ollama and `qwen2.5:3b-instruct`), keeping private files, emails, and class notes strictly on your machine while automating structured web tasks, Google Workspace workflows, offline Office documents, and local QLoRA fine-tuning bundles.

---

## Features Overview

| Area | Capabilities | Core Commands |
| --- | --- | --- |
| **Browser Tasks** | Autonomous DOM/ARIA planner + executor loop, multi-step navigation, form filling, dropdowns, modals, human handoff (`wait_for_human`), session persistence (`spark login`), run replay & HTML reports | `spark <url> "<task>"`, `spark login`, `spark runs`, `spark replay`, `spark report` |
| **Google Forms & Docs** | Structured strict-JSON quiz/form builder, CSV attendance forms, PDF-to-form quizzes, formal letters in Google Docs or crisp A4 local `.docx`/PDF fallback, reference paper templates | `spark form build`, `spark letter`, `spark paper-from-template` |
| **Google Classroom** | Strictly read-only course listing, topic/date-filtered attachment downloads to allowlisted folders, `links.md` for video/web links, local per-class RAG notes Q&A/summaries/quizzes | `spark classroom list`, `spark classroom download`, `spark notes add\|ask\|summarize\|quiz` |
| **Gmail** | Read-only natural-language search, local message explanation, quote/signature collapsing, action extraction, safe attachment download, terminal-only reply drafts, strictly confirmed one-by-one file sending with dedupe | `spark mail search`, `spark mail open`, `spark mail actions`, `spark mail attachments`, `spark mail draft-reply`, `spark mail send-files` |
| **Files & Index** | Allowlisted local SQLite FTS5 incremental indexer with top-20 embedding rerank, exact path tables, duplicate detection, folder summaries, local desktop app launcher | `spark index build\|status`, `spark where`, `spark ask-files`, `spark recent`, `spark duplicates`, `spark folder-summary` |
| **Office & PDF** | Non-destructive Word (`.docx`), Excel (`.xlsx`/`.csv`, formula-preserving), PowerPoint (`.pptx`), PDF (merge/split/extract/rotate/watermark/to-text), template slide filling (`fill-template`), format conversion | `spark office word\|excel\|pptx\|pdf`, `spark fill-template`, `spark recipe run summarize-document\|make-slides\|excel-from-text\|fix-document` |
| **Chat, Batch & Schedule** | Persistent interactive chat session, prompt slash commands, resumable crash-safe queue engine, multi-item CSV/TXT batch execution, strict unattended cron scheduling | `spark chat`, `spark queue`, `spark batch`, `spark schedule` |
| **Safety** | 4-tier classifier (`SAFE`/`CAUTION`/`DANGEROUS`/`BLOCKED`), path allowlist (`allowed_roots`), secret redaction, prompt-injection stripping, append-only audit log, `~/.spark/STOP` kill switch, `audit-repo` | `spark safety`, `spark access`, `spark audit`, `spark stop`, `spark audit-repo` |
| **Local AI & Fine-Tuning** | Ollama + multi-provider fallback, RAG (`spark ingest`/`ask`), opt-in privacy-audited dataset builder + synthetic oracle, Colab/Kaggle QLoRA kit, mock-page eval harness & regression guard | `spark models`, `spark dataset`, `spark train pack\|dry-run`, `spark eval run\|compare`, `spark selftest` |

---

## 5-Minute Quickstart

```bash
# 1. Clone and create Python 3.11+ environment
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[docs,dev]"
playwright install chromium

# 2. Guided first-run setup (checks RAM/Ollama, pulls model, suggests allowlists, runs selftest)
spark setup

# 3. Verify all core subsystems pass offline
spark selftest

# 4. Inspect environment details
spark doctor
```

Run your first task on a web page or local directory:

```bash
spark https://example.invalid/form "Fill Name with Alex Rivera and submit"
spark access add ~/Downloads
spark index build
spark where "quarterly report"
```

---

## Interactive Interface & `/status`

Running `spark` launches Spark's interactive workspace:

- **Header & Gradient Logo:** Displays Spark version, `~`-collapsed working directory, clean git branch + dirty-file count (safely omitted outside git repos), yellow-to-orange gradient `SPARK` banner + bolt (compact one-line layout below 80 columns), cached status summary, active config summary (`model`, recipes, enabled plugins, safety mode, theme), and quick tips.
- **Themes (`dark` / `light` / `mono`):** Persisted in `~/.spark/config.toml`. Switch anytime with `/theme light`, `/theme dark`, `/theme mono`, or `spark config set theme light`. Respects `NO_COLOR` and adapts between truecolor (`COLORTERM=truecolor`) and 256 colors.
- **Multiline Blue Prompt & Live Toolbar:** `Enter` sends or applies completion, `Shift+Enter` or `Alt+Enter` inserts a newline, and the bottom toolbar displays cached cwd/git state, safety mode, live Ollama dot, active model/profile, queue count, and active schedules without blocking typing.
- **`/` Slash Commands & Searchable `/help`:** Typing `/` completes built-in slash commands and registered CLI subcommands automatically. Key commands include `/help [keyword]`, `/status [--live] [--json]`, `/setup`, `/theme`, `/compact`, `/shortcuts`, `/where`, `/recent`, `/clear`, and `/exit`.
- **`@` File Attachments:** Typing `@` fuzzy-completes only indexed or allowlisted non-hidden files; any path outside `allowed_roots` is refused with `spark access add <folder>`.
- **Feature Status (`/status` / `spark status`):** Runs fast (<5s) offline checks across all 19 Spark features (`OK`, `Unverified live`, `Not set up`, `Failing`) merged with `~/.spark/status.json`. Passing `--live [feature ...]` runs an explicitly confirmed, read-only browser check (never submits/edits/sends, Canva excluded, Gmail send always manual, stops cleanly at login/CAPTCHA with `run spark login google`, saves 1 screenshot per probed feature under `~/.spark/debug/status/`).

---

## Usage Examples (Fake Data Only)

### Browser & Forms
```bash
spark login google --show
spark recipe run google-form --input topic="Campus Robotics Survey"
spark recipe run quiz-from-pdf --input pdf=./downloads/study_guide.pdf --input count=5
spark runs --last 10
spark replay <run_id> --dry-run
```

### Classroom & Class Notes
```bash
spark classroom list
spark classroom download "OS 202" --topic "Unit 1" --kinds pdf,slides,docs
spark notes add "OS 202" ~/Documents/Classroom/OS_202
spark notes ask "OS 202" "Compare paging vs segmentation"
spark notes quiz "OS 202" --count 5 --pdf
```

### Gmail (Read & Controlled File Sending)
```bash
spark mail search "unread mails about schedule from this week"
spark mail open 1
spark mail actions --since 7d
spark mail draft-reply 1 --points "Confirming attendance on Friday"

# Preview before sending (requires typing exact email count to confirm when live)
spark mail send-files ./packets --to recipient@example.com --dry-run
spark mail send-files ./packets --to recipient@example.com --draft
SPARK_LIVE_TEST=1 SPARK_TEST_EMAIL=you@example.com spark mail send-files --test --show
```

### Local Files, Office & Templates
```bash
spark office word replace ./docs/proposal.docx --find "Draft" --replace "Final"
spark office pdf watermark ./docs/report.pdf --text "INTERNAL"
spark letter "write a leave letter for tomorrow" --local
spark paper-from-template --template ./templates/paper.docx --content ./notes.md
spark fill-template --template ./templates/deck.pptx --content ./outline.txt --out ./filled_deck.pptx
```

---

## Filling a sample PDF

Fill user content into a sample PDF completely locally while leaving the original PDF untouched.

```bash
spark pdf-analyze ./samples/form.pdf
spark fill-pdf --ref ./samples/form.pdf --content ./notes.txt --preview
spark fill-pdf --ref ./samples/form.pdf --text "Name: Test Person\nCompany: Example Company" --flatten
spark fill-pdf --ref ./samples/letter.pdf --content ./draft.md --mode document --preview
```

| Mode | When used | Output |
| --- | --- | --- |
| `acroform` | PDF has interactive widget fields | Filled NEW PDF copy (optional `--flatten`) + read-back verification |
| `flat_form` | Labels with underscores, dotted leaders, blank boxes, or checkboxes | NEW PDF copy with auto-fit text, vector checkmarks & overlap avoidance |
| `document` | Flowing text / letters / reports / tables / logos | Layout-approximated NEW `.docx` + rendered `.pdf`, fidelity score & side-by-side PNG |

- **Honest limits (`document` mode):** A PDF can be approximated, not copied exactly; an original `.docx`/`.dotx` template gives an exact match (`spark paper-from-template`). Multi-column layouts, rotated text, or unextractable images trigger explicit approval warnings.
- **Scanned PDFs:** PDFs with no selectable text use `tesseract` + `pytesseract` if installed; otherwise Spark reports `scanned PDF: install tesseract for OCR` and stops cleanly.
- **Fonts:** System fonts are matched locally via `fc-match` and substitutions are shown on the approval screen. Optional full rendering/layout support uses `pip install "spark_cli[pdf]"`.

---

## Write a paper from a reference paper

Analyze any conference paper (`.pdf`, `.docx`, or `.dotx`), collect your own section content interactively, approve the layout plan, write it into Google Docs matching that structure (1-column title block + continuous section break + 2-column body + empty figure frames + references), download `.docx`/`.pdf`, and verify structural fidelity:

```bash
spark paper --ref ./samples/conference_paper.pdf --docs --show
# Or inside interactive `spark`:
#   /paper --ref @samples/conference_paper.pdf --docs
#   use the conference paper at ./samples/conference_paper.pdf as the format and write my paper
# Resume after Ctrl+C cleanly without re-asking finished sections:
spark paper --resume 20261214_120000_ab12cd --docs
```

- **Per-section collection options:** Paste prose directly, attach `@notes.md` / `@sec.docx`, type `skip` (visibly highlighted `[Placeholder: ...]`), type `draft <short notes>` (local model drafts strictly from your notes with no invented numbers/citations, marked `DRAFT - review`), or type `all` to paste an entire manuscript (unknown Roman headings prompt `add / merge / ignore`).
- **Structure only — never copy text or figures:** Reference sentences, logos, and images are never copied into your paper; figures become empty `Insert Figure n here` frames with your caption.
- **Honest approximation:** Google Docs can approximate a conference layout; for the exact template use the conference's official `.docx`/`.dotx` as the reference.
- **Fidelity & refinement:** Compares downloaded PDF geometry across 5 aspects (`title_block`, `columns`, `headings`, `figures`, `margins`), offers one refinement pass on the same Doc keeping the highest score, and saves a side-by-side PNG in `~/.spark/outputs/papers/<id>/`.
- **Direct Docs fallback:** If a Google Docs menu fails twice, Spark offers `[l]` to build a clean two-column `.docx` locally (Stage 15C builder) and import it via Google Drive upload (`set_input_files`), or `[c]` to continue manually without losing collected content in `~/.spark/papers/<id>/content.json`.

### Guided Paper Troubleshooting

| Issue | Resolution |
| --- | --- |
| Reference file is outside allowlisted folders | Interactive mode prompts `<folder> is not allowed yet. Add it now? [y/n]`; answer `y` to allow and continue immediately. |
| Direct Docs step (`Page setup`, `Columns`, etc.) fails twice | Choose `[l]` to build the two-column `.docx` locally and import it to Drive/Docs, or check the debug screenshot in `~/.spark/debug/`. |
| Low `columns` or `margins` fidelity score | Run the offered automatic refinement pass, or manually adjust via `Format > Columns > More options` / `File > Page setup`. |
| Docs asks to sign in or shows overlays | Spark dismisses Gemini/template panels automatically and pauses with `wait_for_human` if sign-in is required. |

---

### Fine-Tuning Workflow (`dataset` -> `train` -> `import` -> `eval` -> `switch`)
```bash
spark dataset include <allowlisted_run_id>   # Strictly opt-in; private recipes always refused
spark dataset stats
spark dataset build                          # Generates JSONL + runs mandatory privacy audit
spark train dry-run                          # Fast offline schema/token check (no weight download)
spark train pack                             # Writes private bundle zip in ~/.spark/train/
# Train on Google Colab / Kaggle T4 GPU with colab_train.ipynb -> download Q4_K_M GGUF
spark models import-gguf ./spark-tuned-q4_k_m.gguf --name spark-tuned
spark eval run --model qwen2.5:3b-instruct --suite quick
spark eval run --model spark-tuned --suite quick
spark eval compare qwen2.5:3b-instruct spark-tuned
spark models use spark-tuned                 # Auto-reverts if tuned eval drops >5 pts unless --force
spark models use previous                    # Instant safe rollback
```

---

## The Spark folder

Instead of typing long file paths repeatedly, initialize a dedicated Spark workspace folder (`~/Videos/spark` by default, configurable via `workspace` in `~/.spark/config.toml`):

```bash
spark workspace init          # Creates folders + README guides, allowlists root, builds local index
spark workspace status        # Shows per-folder counts, sizes, newest files & index freshness
spark workspace sort          # Previews & moves files from inbox/ into matching folders
spark workspace undo          # Restores the last batch moved by sort
spark workspace watch         # Optional polling watcher (incremental local indexing only)
```

Inside interactive mode, `/workspace init|sort|undo|status` exposes the same commands, and typing `browse` at any file prompt lists matching files from your Spark folder.

### Folder Map

| Subfolder | Purpose |
| :--- | :--- |
| `papers/` | Reference papers and templates (`.pdf`, `.docx`, `.dotx`, `.pptx`) |
| `pdf/` | General single-column PDFs and handouts |
| `docs/` | Word & text documents (`.docx`, `.txt`, `.md`) |
| `sheets/` | Spreadsheets & CSV/TSV files (`.xlsx`, `.csv`) |
| `slides/` | Presentation decks (`.pptx`) |
| `images/` | Images, figures, diagrams (`.png`, `.jpg`, `.svg`) |
| `videos/` | Video files (`.mp4`, `.mov`, `.mkv`, `.webm`) |
| `audio/` | Audio files (`.mp3`, `.wav`, `.m4a`) |
| `notes/` | Class notes & default Classroom downloads (`notes/<Class>/`) |
| `mail/` | Mail attachments downloaded by Spark |
| `downloads/` | Web files downloaded by Spark |
| `content/` | Your source text/content files (`notes.txt`, drafts) |
| `outputs/` | Files generated by Spark (`outputs/letters/`, `outputs/papers/`, `outputs/pdf-fill/`, `outputs/summaries/`) |
| `inbox/` | Drop anything here — `spark workspace sort` classifies & moves files safely |

### Examples

```bash
# Refer to a paper placed in ~/Videos/spark/papers/ without typing the folder path:
spark paper --ref sample_paper.pdf

# Use @filename mentions resolved from your Spark folder or local index:
spark "fill-pdf --ref application_form.pdf --content applicant_notes.txt"

# Natural-language requests using Spark folder defaults:
spark "write my paper using the paper in my spark folder"
spark "upload the videos in my spark folder"    # Still asks made_for_kids, defaults private, previews & confirms
```

*Safety note:* Dropping files into `inbox/`, `videos/`, or `content/` never triggers an automatic upload or email send. Sensitive filenames such as `.env` or keys follow local index exclusion rules (metadata only).

---

## What Spark Will Never Do

- **Never solve or bypass CAPTCHAs, Turnstile, proof-of-work gates, or bot-block pages:** Always hands control cleanly to you (`wait_for_human`) or stops immediately without retries/evasion.
- **Never guess credentials or type into secret fields:** Password, OTP, and payment card fields are `BLOCKED` for the model and handed to you.
- **Never send emails without full preview + exact typed confirmation:** `gmail-send-files` refuses unattended runs (`schedule`, `replay`, `--yolo`), checks fields in Compose before clicking Send, deduplicates by `(sha256, recipient)`, caps distinct recipients (`25`) and mail size (`25 MB`), and halts on limits/CAPTCHAs.
- **Never permanently delete files or silently overwrite originals:** File deletions move to `~/.spark/trash/`, and Office/PDF tools write suffixed copies (`-edited`, `-filled`, `-cleaned`) by default.
- **Never allow unattended `DANGEROUS` actions:** Scheduled and replayed workflows enforce strict safe boundaries.
- **Never export private sources to training data:** Gmail, Classroom, class notes, file index, letters, user profiles, Canva data, and personal documents are permanently blocked from `spark dataset`.

---

## Known Limits

- **Canva anti-bot protection:** Live browser automation (`--mode canva-live`) is marked **`unsupported: blocked by Canva`** because Canva serves bot-challenge pages to automated browsers. Export your presentation from Canva first (`Share > Download > Microsoft PowerPoint .pptx`) and run `spark fill-template --template <file.pptx> --content <your notes>`.
- **Upstream Google UI changes:** Google Docs/Forms/Classroom/Gmail rely on accessibility/DOM roles and text locators that may shift if upstream web UIs change; use `--local` for letters/documents whenever needed.
- **Small local models on CPU (~6.6 GB RAM):** 3B/4B quantized models run completely offline on CPU, so multi-step live benchmarks (`--suite basic`, 20 tasks) take several minutes on CPU; use `--suite quick` (6 tasks) or Colab/Kaggle T4 GPUs for fine-tuning.

---

## Running Tasks in the Background

Queue tasks or recipes in the background and check progress without leaving your session:

```bash
spark bg "Summarize https://example.com"
spark bg --recipe page-summarizer --arg url=https://example.com
spark jobs                  # table: ID, task, status, step, elapsed, tab, waiting reason
spark jobs --watch          # live updating table
spark jobs show <job_id>    # inspect job status + ~/.spark/jobs/<job_id>/steps.log
spark jobs pause <job_id>
spark jobs resume <job_id>
spark jobs cancel <job_id>
spark jobs clear            # removes finished jobs only
```

Inside interactive `spark`, use `/bg <task>` or append ` &` to any prompt (`summarize https://example.com &`), then inspect with `/jobs`, `/jobs --watch`, `/job <id>`, `/pause <id>`, `/resume <id>`, `/cancel <id>`, and `/jobs clear`.

- **Worker pool & RAM guard (`config.toml`):** `max_workers` (default `2`, hard cap `3`), `parallel_model_slots` (default `1`; `2` only when `fast_model` is set), `min_free_ram_mb` (default `1200`), and `actions_per_minute` (default `60`, plus `>= 1s` per-domain spacing).
- **Safety:** Concurrent jobs share one confirmation queue (`[Job <id>]` one prompt at a time; timeout defaults to NO on that action only), per-job resource locks, separate tabs inside one browser profile, and `gmail-send-files` / `verify-all` / `DANGEROUS` recipes stay strictly exclusive.
- **CPU / 6 GB RAM note:** On a CPU-only 6 GB machine the local model is shared through one queue, so parallel jobs help mainly with waiting-heavy tasks (downloads, uploads, page loads).

---

## Privacy & Security

- All personal data (`~/.spark/user_profile.yaml`, index SQLite DB, mail reads, class notes RAG) stays local and is never uploaded to cloud LLMs.
- Unrecognized web/email text is wrapped in `<page>...</page>` with prompt-injection stripping.
- Run `spark audit-repo` before releases or commits to verify zero secrets, PII, tracked junk, or oversized files exist in the tree. See [SECURITY.md](SECURITY.md) and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| Google Docs/Forms/Classroom/Gmail shows sign-in | Run `spark login google` once in a visible window (`--show` is default). |
| Google Forms/Docs overlays block controls | Spark automatically dismisses modals, side panels (e.g. "Help me create"), and Getting Started tooltips via ARIA controls before typing; check `~/.spark/debug/verify/` screenshots if an account dialog persists. |
| Google Docs or Drive tab closes on download | Spark recovers active pages via `current_page()` and downloads exports through the authenticated session cleanly without breaking on popup tabs. |
| Google Classroom scanning limits | Classwork scanning checks up to 15 most recently active courses and 60 items by default, expanding cards and item details read-only; narrow scope with `--topic`, `--since`, or `--kinds`. |
| Inspecting or cleaning verification test items | Run `spark cleanup list` (or `spark cleanup list --links` to show URLs in the terminal) to view test forms, docs, and verify downloads tracked in `~/.spark/created_items.json` for manual deletion. |
| Canva blocks automated browser | Export `.pptx` manually from Canva and use `spark fill-template --template file.pptx`. |
| Path denied (`outside allowed roots`) | Allowlist the folder explicitly: `spark access add <folder>`. |
| Ollama offline or slow on CPU | Start `ollama serve`, pull `qwen2.5:3b-instruct`, or run `spark doctor` / `spark selftest`. |
| Kill switch triggered / queue paused | Clear `~/.spark/STOP` with `spark stop --clear` and resume via `spark queue resume <id>`. |
| Recipe step fails mid-run | Run `spark diagnose [run_id]` (defaults to the latest failed run) to inspect the failing step, tried locators, visible ARIA controls, overlays, and screenshot path (`~/.spark/debug/`); then resume from that step with `spark resume <run_id>` (or choose `[r] retry`, `[s] skip`, `[c] continue manually`, `[a] abort`). |
| Checking end-to-end flows with natural-language prompts | Run `spark accept --mock-only` for local/mock checks (`file-index`, `office`, `youtube-preview`, `chat`, `bg-jobs`, `agent-mock`) or `SPARK_LIVE_TEST=1 spark accept --feature <name> --repeat 3` (requires typing `YES`) to verify live flows; pass `--list` to inspect all planned prompts first. |
| CI / non-color logs needed | Pass `--no-dashboard` or set `NO_COLOR=1` and `SPARK_NON_INTERACTIVE=1`. |

---

## Roadmap

- Multimodal screenshot action grounding for complex canvas-based web apps
- Expanded local Office chart/table layout fidelity without LibreOffice dependencies
- Multi-profile backup/sync utilities with encrypted export archives

See [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [docs/DEMO.md](docs/DEMO.md), and [LICENSE](LICENSE).

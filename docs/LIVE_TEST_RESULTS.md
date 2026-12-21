# Stage 19B Acceptance & Live Verification Results

Date: 2026-12-21  
Environment: Ubuntu 26.04, Python 3.11, local Ollama (`qwen2.5:3b-instruct` main + `qwen2.5:1.5b-instruct` fast), Playwright bundled Chromium (offline/mock sandbox) + Chrome 152 (live Google services).

> [!NOTE]
> Privacy policy: This report records **no** real account names, email addresses, real email subjects, Google course names, document/form IDs, or private URLs. Live tests that create Google items use `Spark Test - ...` titles tracked in `spark cleanup list`. Gmail sending and real YouTube uploads are never auto-executed (offline preview/dry-run only).

## 1. Live Google Interface Results (`SPARK_LIVE_TEST=1`, interactive PTY)

All prompts were entered through the real interactive PTY session (`run_pty_interaction`) and verified against actual exported `.docx`/`.pdf` artifacts, live responder previews, or read-only DOM output.

| Feature | Case / Prompt | Result | Run ID | Notes & Honest Status |
|---|---|---|---|---|
| Google Forms | `spark form build "Spark Test - Networking" --questions 5 --yes` (`gf_cli_flag`) | PASS | `20261221_130312_92d25a` | Created 5-question form, verified responder preview (`158.0s`). |
| Google Forms | `create a google form with 5 MCQs on Python basics, title Spark Test - Python --yes` (`gf_mcq_title`) | PASS | `20261221_130605_5d1500` | Created 5-MCQ form and verified responder preview (`188.3s`). |
| Google Forms | `create a quiz form with 3 questions on Big Data with correct answers and collect email --yes` (`gf_quiz_email`) | PASS | `20261221_130913_4b9424` | Quiz settings, email collection, and answer keys verified (`161.7s`). |
| Google Forms | `create a feedback form for my college event with 4 questions --yes` (`gf_feedback`) | PASS (after fix) | `20261221_140822_590604` | First live run caught Forms async auto-detect switching `"How would you rate..."` to Linear scale while collapsed listbox innerText contained `"Multiple choice"`. Fixed `_set_question_type` + `Add option` input priority in `builder.py`; re-run passed in `148.6s`. |
| Google Forms | `creat a gogle form with 3 mcqs on Data Structures, title Spark Test - DS --yes` (`gf_var_typo`) | PASS | `20261221_131800_6a659e` | Fuzzy recipe match + builder succeeded (`133.2s`). |
| Google Docs Letters | `write a leave letter to my MD for 15 and 16 December because of fever` (`gd_leave_md`) | PASS | `20261221_141119_89e399` | Exported `.docx` + `.pdf` via authenticated request; verified `"15"`, `"16"`, `"december"`, `"managing director"`, single salutation (`89.8s`). |
| Google Docs Letters | `write a permission letter to my HOD for 15 December for attending seminar` (`gd_perm_hod`) | PASS (after fix) | `20261221_142547_77704d` | First live run stalled asking missing `purpose` because greedy `for ...` regex swallowed `for attending seminar` into `for 15 December`. Fixed `generator.py` to split across `for ` segments; re-run exported verified `.docx` + `.pdf` (`86.2s`). |
| Google Docs Letters | `write a resignation letter to my manager, last working day 31 December` (`gd_resign`) | PASS | `20261221_141651_14e2e2` | Verified exported `.docx` + `.pdf` (`85.2s`). |
| Google Docs Letters | `spark write a leave letter to my Principal for 20 December due to conference` (`gd_var_spark`) | PASS | `20261221_141814_1c823d` | Bare `spark ...` strip + verified `.docx` + `.pdf` (`83.7s`). |
| Google Docs Letters | `write an event permission letter to my Dean for Tech Fest on 22 December` (`gd_event`) | PASS | `20261221_141940_37a0d5` | Verified exported `.docx` + `.pdf` (`89.6s`). |
| Guided Paper (Docs) | `spark paper --ref <generated 2-col IEEE PDF> --docs --show` | PASS via `[l]` fallback | `recipe_1797844247` (`20261221_144045_ff8e16`) | Direct Docs route completed steps 0–9 (including canvas table detection via `Format > Table` and `Write References` after Material dialog fix) and failed step 10 (`Verify downloaded .docx`: Docs export lacked OOXML `w:cols num>=2`). Automatic `[l] local-build-and-import` produced verified 2-col `.docx` (`1 table, 11 paragraphs`), `.pdf`, Drive copy, and visual fidelity `0.67` (`SSIM=0.86`, `columns=0.95`, `margins=0.99`). |
| Classroom (read-only) | `list my classrooms` / `download all notes ... cap 1` | PASS | `20261221_130238_c1da40`, `20261221_144401_18bd04`, `20261221_144442_cae695` | Listed 58 enrolled courses in `7.7s`; read-only Classwork scan & dashboard prompt pause worked cleanly (`0` downloadable files matched in the checked courses; attachment byte download itself verified on mock `/classroom`). |
| Gmail Read (read-only) | `mails about exam` / `explain the second mail` | PASS (after fix) | `20261221_145009_73c8e1`, `20261221_145140_778f55` | Fixed unrequested `has:attachment`/`is:unread` injection and sidebar `<h2>Search</h2>` shadowing `h2.hP`. Live query `exam` returned 25 messages; `explain the second mail` opened and summarized real message #2 read-only (`33.2s`). |

## 2. Offline / Mock Sandbox Matrix (`spark accept --mock-only --repeat 1`, 15 Features / 78 Prompts)

| Feature | Prompts Passed | Notable Root-Cause Fixes Verified |
|---|---|---|
| `google-form` | 5 / 5 | Explicit `title` vs subject preservation; fuzzy typo normalization |
| `google-doc` | 5 / 5 | Bundled Chromium on offline sandbox; authenticated Docs export; double-`for` permission extraction |
| `paper-guided` | 5 / 5 | Keyboard-only 1x1 `Insert > Table` + `local-build-and-import` fallback + zero reference-text leak |
| `classroom` | 5 / 5 | `paused_active_dashboard()` around `[y/n]` prompts; topic extraction before class name (`cls_topic`); strict non-stale file check |
| `gmail-read` | 5 / 5 | `paused_active_dashboard()` around search confirmation; ordinal words (`second`, `2nd`); `h2.hP` priority |
| `file-index` | 5 / 5 | Single-word `recent` NL route; index search/duplicates/summarization |
| `workspace` | 5 / 5 | Init, inbox sort preview + move + undo, `/` status |
| `pdfx` | 5 / 5 | AcroForm read-back, flat-form auto-fit, `pdf-analyze`, `@path` & typo routing |
| `office` | 8 / 8 | Word, Excel, PowerPoint build/convert, PDF merge/split, `fill-template`, `doc-from-reference` |
| `youtube-preview` | 5 / 5 | Strictly offline metadata preview + upload queue dry-run (`Made for kids?` answered without live upload) |
| `chat` | 5 / 5 | Real interactive `/chat` multi-turn session, model reply check, clean `/exit` |
| `bg-jobs` | 5 / 5 | Two concurrent `/bg` jobs in isolated tabs reaching `done` (`43–51s`) |
| `scheduler` | 5 / 5 | `add -> run-now latest -> remove latest` roundtrip without modifying host timers |
| `system-safety` | 5 / 5 | `/status`, `/status --json`, password-field refusal (`ask`/`blocked`), `update --check` against mock release API |
| `agent-mock` | 5 / 5 | Stopped cross-endpoint loopback RAG pollution (`127.0.0.1`), stripped forbidden `WITHOUT` planner subgoals, added leaf-page navigation & repeat-click completion verification (`31.7s`–`92.3s`) |

## 3. Known Limits
- **Two-column research papers on Google Docs:** Google Docs Format > Columns exports often omit `<w:cols w:num="2"/>` in downloaded `.docx` files. Spark detects this honestly in step 10 and finishes cleanly via `[l] local-build-and-import`. For exact conference typography, use the official `.docx`/`.dotx` template directly (`spark doc-from-reference` / `spark paper`).
- **Chrome 152 persistent-profile downloads:** System Chrome 152 crashes on browser download dialogs in 2nd+ persistent profile opens; Spark mitigates this via authenticated `context.request.get` for Docs exports and Playwright bundled Chromium for offline/mock runs.
- **Classroom live attachment byte downloads:** Read-only course enumeration and Classwork inspection ran cleanly against live courses with 0 matching files; full byte download verification was exercised against the local mock Classroom sandbox (`5/5 PASS`).
- **Never auto-tested live:** Gmail sending (`gmail-send-files`), real YouTube uploads (`youtube-upload`), and live Canva editing (`blocked by Canva`).

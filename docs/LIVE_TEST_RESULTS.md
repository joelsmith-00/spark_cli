# Stage 7G — Live Google Forms Verification Results

**Date:** 2026-12-03  
**Workspace:** `/home/joel-smith/spark_cli`  
**Mode:** Visible Chromium (`--show`) using saved `default` profile, English UI (`hl=en`)  
**Commits:** `11ac2af` (editor/options/Publish/preview fixes), `ac9e02f` (quiz/email/answer-key fixes)

> **Safety & Privacy Scope:** Only new draft forms prefixed `"Spark Test - "` were created. Existing user forms were never opened or modified, sharing permissions and collaborator lists were never altered, and no created form was ever submitted as a respondent.

---

## Target Checklist (`a` – `h`)

| Item | Requirement | Status | Observed Evidence |
| --- | --- | --- | --- |
| **a** | Open Forms and start a Blank form | **PASS** | `spark inspect https://forms.google.com` confirmed signed-in Workspace session (`[10] option "Blank form"`). Runs `20261203_220206_3bf2a8`, `20261203_231444_a00335`, and `20261203_232252_c17629` opened Blank forms cleanly on attempt 1. |
| **b** | Set title and description | **PASS** | Dismissed blocking modals and populated `Form title` (`"Spark Test - ..."`) and `Form description` via `aria-labelledby` resolution and real keyboard input (`generator.py` preserves `"Spark Test - "` prefix). |
| **c** | Add 3 MCQ questions with 3–4 options each and set Required | **PASS** | Verified all 3 cards in both standard (`20261203_220206_3bf2a8`) and quiz (`20261203_231444_a00335`) runs had all 4 populated options (zero leftover `"Option 2"`/`"Option 3"` placeholders) and `Required` toggled. |
| **d** | Autosave detected and edit URL read correctly | **PASS** | Autosave check (`All changes saved in Drive` / idle `/forms/d/.../edit` check) completed on attempt 1 across live runs, recording `/forms/d/<id>/edit`. |
| **e** | Responder link extracted from Send/Publish and dialog closed without changing sharing | **PASS** | Updated 2026 Google Forms `"Publish"` -> confirm `"Publish"` -> `"Open published form settings"` -> read `input[aria-label*="Link for sharing"]` / `"Copy responder link"` returning live `/forms/d/e/.../viewform?usp=publish-editor` links without opening sharing or adding collaborators. |
| **f** | Preview verification opens responder link in a new tab (view-only) and counts question blocks | **PASS** | `verify_responder_preview` reported `✔ Verified 3/3 questions in responder preview.` on both standard (`20261203_220206_3bf2a8`) and quiz+email (`20261203_231444_a00335`) runs (filtering out the `Email` block when `collect_email=True`). |
| **g** | Quiz mode + email collection (`--quiz --email`): `Make this a quiz` on, Answer key + points per question, `collect email` on | **PASS** | Run `20261203_231444_a00335` (`spark form "Spark Test - Quiz" --questions 3 --type mcq --quiz --email --yes --show --no-dashboard`) completed all 10 steps in `57.4s` (1 attempt each, 0 fallbacks). Direct inspection of the live form confirmed `Total points: 3`, `"This form is collecting emails"`, `Make this a quiz: true`, `"Responder input"` selected, and all 3 cards populated. |
| **h** | Ctrl+C (`SIGINT`) interrupt after Q2 + `spark recipe resume <run_id>` with no duplicate questions | **PASS** | Interrupted `"Spark Test - Resume Quiz"` (`run_id=20261203_232252_c17629`) via `SIGINT` at `completed_questions=2` (`completed_steps=[0..5]`). Executed `spark recipe resume 20261203_232252_c17629 --show --no-dashboard`; all 5 resume steps completed on attempt 1 (0 fallbacks), preview reported `✔ Verified 3/3 questions in responder preview.`, and editor inspection confirmed `CARD COUNT: 3` (distinct Q1, Q2, Q3 with no duplicates) and `Total points: 3`. |

---

## Real Google Forms UI Findings Addressed

1. **Blank form tile role:** The template gallery renders `"Blank form"` with `role="option"` rather than `role="button"`.
2. **Blocking Workspace modals:** New forms can display a Gemini `"Getting started"` dialog or an unsolicited `"Publish form"` notice modal; `_dismiss_onboarding_dialogs` closes blocking `role="dialog"` modals before editing.
3. **`aria-labelledby` form/question boxes:** `Form title`, `Form description`, and `Question` (`role="textbox"`) expose their accessible names via `aria-labelledby` references instead of `aria-label`. `_get_question_cards` resolves both attributes dynamically.
4. **Closure option value reverts:** Typing rapidly into newly appended `<input aria-label="option value">` fields can revert `"Option 2"`/`"Option 3"` asynchronously unless blurred and re-verified. `_fill_choice_options` blurs each option via `Tab` and runs a 2-pass readback verification loop.
5. **Settings tab quiz & email controls:**
   - `"Make this a quiz"` is a `role="checkbox"` toggle.
   - Email collection sits behind Settings -> `button "View responses settings"` -> `listbox "Select how to collect responder emails"` (`"Responder input"` / `"Verified"`).
6. **Detached Answer Key container & feedback modal:** Clicking `"Answer key and points"` mounts `"Choose correct answers:"`, `spinbutton "points"`, option `checkbox`es, and `"Done"` outside the original collapsed question card container, while `"Add answer feedback"` opens a page-level `"Add feedback"` `role="dialog"` with `"Enter feedback"` and `"Save"`.
7. **Spinbutton commit events for points:** `<input type="number" aria-label="points">` (`role="spinbutton"`) requires real typing plus `input`/`change` event dispatch, `Enter`, and `Tab` blur so `Total points` updates persistently.
8. **2026 `"Publish"` flow replacing `"Send"`:** Modern Google Forms uses `"Publish"` -> `"Publish"` confirmation -> `"Open published form settings"` and exposes the responder URL via `input[aria-label*="Link for sharing" i]` / `"Copy responder link"`.
9. **Mock regression coverage:** Both non-quiz modern (`aria-labelledby` + `Publish`) and quiz+email+detached-Answer-Key flows were reproduced in `spark_cli/browser/test_page.py` (`/forms/u/0/modern` -> `/forms/d/mock-modern-123/edit`) and covered by automated tests in `tests/test_forms_builder.py`.

---

## Known Limitations & Operational Notes

- Signed-in `"default"` browser profile must already be authenticated (`spark inspect https://forms.google.com` or `spark login google`); the automation never enters credentials or handles CAPTCHA/2FA challenges.
- Live runs against `docs.google.com` enforce Stage 6 Safety Gate (`CAUTION` prompts for creating or resuming edits on Google Forms unless `--yolo` or user confirmation `[y]`/`[a]` is given).
- Clipboard copy in `"Copy responder link"` requires X11/Wayland clipboard tooling (`xclip`/`xsel`/`wl-paste`) on Linux; reading `<input aria-label*="Link for sharing" i]` directly provides a reliable primary/fallback path.
- Default `Option 1`..`Option N` timing relies on settled Chromium focus; aggressive external window focus stealing during headless=False typing can still trigger a retry (handled by per-step `retries=2` + `stale_done` cleanup).

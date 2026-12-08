# Security Policy

## Defense-in-Depth Architecture
Spark CLI enforces strict local-first safety boundaries across every workflow:

1. **Four-Tier Action Classifier (`spark_cli/safety/risk.py`, `rules.yaml`):**
   - `SAFE`: read-only browsing, form filling into non-secret inputs, scrolling.
   - `CAUTION`: file uploads, non-destructive writes; prompts for confirmation in normal/strict modes.
   - `DANGEROUS`: destructive actions, sending external messages (`gmail-send-files`), deleting items; always requires explicit confirmation and refuses unattended execution (`schedule`, `replay`, `--yolo`).
   - `BLOCKED`: password/OTP/card input fields (triggers human handoff via `wait_for_human`), executable downloads/executions, access outside `allowed_roots`, and protected paths (`~/.ssh`, `~/.gnupg`, `~/.config`, `~/.aws`, `~/.spark/profiles`, `/etc`, `/proc`, `/sys`, `/boot`).
2. **Untrusted Web & Mail Data:** External web pages, emails, PDFs, and Classroom posts are treated strictly as untrusted data isolated in `<page>` tags with prompt-injection stripping (`detect_and_strip_injection`).
3. **Privacy-First Local Storage:** Personal files, mail bodies, Classroom notes, and user profile values (`~/.spark/user_profile.yaml`) are never sent to cloud models, never committed, and never written into fine-tuning exports. Dataset exports require explicit per-run opt-in and fail on secret, email, phone, profile, or blocklist hits.

## What Spark Will Never Do
- Never solves or bypasses CAPTCHAs, proof-of-work gates, or anti-bot challenges (stops cleanly and calls `wait_for_human` or reports the block).
- Never guesses credentials or types into password/OTP/payment fields.
- Never silently deletes user files or overwrites originals by default.
- Never sends emails without showing the full preview and verifying exact typed confirmation.

## Reporting a Vulnerability
Do **not** open a public issue containing exploit payloads, credentials, or private URLs. Contact the repository maintainers privately or run `spark audit-repo` immediately if you suspect an accidental credential leak.

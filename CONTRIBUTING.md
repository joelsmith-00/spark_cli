# Contributing to Spark CLI

Thank you for helping improve Spark CLI!

## Development Setup
1. Clone the repository and create a Python 3.11+ virtual environment:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev,docs]"
   playwright install chromium
   ```
2. Run offline tests (excludes live external service tests):
   ```bash
   pytest -m "not live" -q
   ```
3. Verify offline diagnostics and repository privacy hygiene before opening a PR:
   ```bash
   spark selftest
   spark audit-repo
   ```

## Guidelines
- Keep code modular, typed, and well-documented without duplicating helpers.
- Never commit secrets, personal emails, usernames, private template links, datasets (`dataset/`), weights (`*.gguf`, `*.safetensors`), or local `~/.spark/` artifacts.
- All filesystem access must go through `spark_cli.safety.paths.check_path`, and every new browser or agent flow must preserve Stage 6 risk classifications and tests.

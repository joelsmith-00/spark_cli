# Spark CLI Demo Script (`docs/DEMO.md`)

Run these 10 offline/mock-safe commands (or execute `./scripts/demo.sh` inside an isolated temporary `SPARK_HOME`) to tour Spark CLI end to end with zero network or private account dependencies:

1. **`spark version`**
   Expected: Displays the Spark banner and `Spark CLI v1.0.0`.
2. **`spark selftest`**
   Expected: Runs offline probes (< 10s) for Config/`~/.spark` layout, Safety Classifier, Headless Browser + Snapshot + TypeAction, Queue Engine, SQLite FTS5 Index, Office Word/PPTX tools, and Ollama check (`PASS` or `WARN` if Ollama is off), printing `✔ Selftest PASSED`.
3. **`spark doctor`**
   Expected: Displays system diagnostics including Python version, Chromium launch, Ollama/RAM status, active/tuned models, safety mode, allowlisted folders, schedules, plugins, and `~/.spark` disk usage.
4. **`spark audit-repo --no-history`**
   Expected: Scans repository files for secrets, personal tokens, large (>2 MB) files, and stray/junk artifacts; prints `Tree Findings: 0` and `Overall Status: PASS`.
5. **`spark access add /tmp/spark_demo_box`**
   Expected: Adds `/tmp/spark_demo_box` to `allowed_roots` in `access.toml` cleanly.
6. **`spark office word replace /tmp/spark_demo_box/sample.docx --find Draft --replace Final`**
   Expected: Creates a non-destructive copy (`sample-edited.docx`) leaving the original untouched.
7. **`spark index build --path /tmp/spark_demo_box && spark where "sample"`**
   Expected: Indexes the temporary folder into SQLite FTS5 and displays a Rich table with full absolute paths.
8. **`spark dataset build --max 40 --synth 40`**
   Expected: Generates 40 synthetic browser-action JSONL examples + content-generation JSONL + `dataset_card.md`, runs automatic privacy audit (`PASSED — 0 hits`).
9. **`spark train dry-run && spark train pack`**
   Expected: Validates Qwen chat JSONL schema offline in <1s and packages the audited dataset + QLoRA scripts + Colab notebook zip under `~/.spark/train/`.
10. **`spark eval run --model fake-demo --suite quick --limit 2`** *(or `--suite quick` when running live Ollama)*
    Expected: Runs local mock-page benchmark tasks and reports success rate, average steps, invalid JSON rate, repeat rate, and duration.

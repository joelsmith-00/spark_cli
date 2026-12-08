#!/usr/bin/env bash
set -euo pipefail

# Offline-safe Spark CLI demo using an isolated temporary SPARK_HOME and mock files.
SPARK_BIN="${SPARK_BIN:-.venv/bin/spark}"
if ! command -v "$SPARK_BIN" >/dev/null 2>&1 && [[ ! -x "$SPARK_BIN" ]]; then
  SPARK_BIN="spark"
fi

DEMO_ROOT="$(mktemp -d /tmp/spark_demo_XXXXXX)"
export HOME="$DEMO_ROOT"
export SPARK_HOME="$DEMO_ROOT/.spark"
export SPARK_NON_INTERACTIVE=1
export NO_COLOR=1

cleanup() {
  rm -rf "$DEMO_ROOT"
}
trap cleanup EXIT

mkdir -p "$DEMO_ROOT/work"
cat > "$DEMO_ROOT/work/demo_notes.txt" <<'EOF'
Spark CLI Demo Notes
Local SQLite FTS5 search target: telemetry-calibration-42.
EOF

echo "=== 1. Version ==="
"$SPARK_BIN" version

echo "=== 2. Offline Selftest ==="
"$SPARK_BIN" selftest

echo "=== 3. Repository Hygiene Audit ==="
"$SPARK_BIN" audit-repo --no-history

echo "=== 4. Safety Access + File Index + Search ==="
"$SPARK_BIN" access add "$DEMO_ROOT/work"
"$SPARK_BIN" index build --path "$DEMO_ROOT/work"
printf "n\n" | "$SPARK_BIN" where "demo_notes" || true

echo "=== 5. Office PowerPoint Deck Build ==="
cat > "$DEMO_ROOT/work/outline.json" <<'EOF'
{
  "title": "Spark Demo Deck",
  "subtitle": "Offline Safe Demo",
  "slides": [{"title": "Overview", "bullets": ["Allowlisted I/O", "Local Index"]}]
}
EOF
"$SPARK_BIN" office pptx build "$DEMO_ROOT/work/outline.json" --out "$DEMO_ROOT/work/demo.pptx"

echo "=== 6. Dataset Build, Audit, Train Dry-Run & Pack ==="
"$SPARK_BIN" dataset build --max 30 --synth 30
"$SPARK_BIN" dataset stats
"$SPARK_BIN" train dry-run
"$SPARK_BIN" train pack

echo "=== Demo Complete (cleaned up $DEMO_ROOT) ==="

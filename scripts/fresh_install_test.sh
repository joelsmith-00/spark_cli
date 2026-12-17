#!/usr/bin/env bash
# Clean-room installation test inside a fresh temporary HOME.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP_HOME="$(mktemp -d)"

cleanup() {
    rm -rf "$TMP_HOME"
}
trap cleanup EXIT

export HOME="$TMP_HOME"
export SPARK_HOME="${TMP_HOME}/.spark"
export NO_COLOR=1
export PATH="${TMP_HOME}/.local/bin:${PATH}"

echo "==> Running clean-room install.sh inside ${TMP_HOME}"
bash "${REPO_ROOT}/install.sh" \
    --yes \
    --no-ollama \
    --no-optional \
    --dir "${TMP_HOME}/.local/share/spark-cli"

echo "==> Verifying installed launcher: spark --help"
"${TMP_HOME}/.local/bin/spark" --help >/dev/null

echo "==> Verifying offline selftest inside fresh HOME"
"${TMP_HOME}/.local/bin/spark" selftest

echo "==> Checking install.log & version"
test -f "${SPARK_HOME}/install.log"
"${TMP_HOME}/.local/bin/spark" version

echo "✔ Clean-room fresh install test passed!"

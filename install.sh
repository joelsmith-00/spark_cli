#!/usr/bin/env bash
# Spark CLI - Automated Environment Installer (Stage 1)
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

echo "⚡ Initializing Spark CLI installation..."

# Check Python 3.11+
if ! command -v python3 &>/dev/null; then
    echo "✘ Python 3 is not installed or not in PATH. Please install Python 3.11+."
    exit 1
fi

PY_VERSION=$(python3 -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")
PY_MAJOR=$(echo "$PY_VERSION" | cut -d. -f1)
PY_MINOR=$(echo "$PY_VERSION" | cut -d. -f2)

if [ "$PY_MAJOR" -lt 3 ] || { [ "$PY_MAJOR" -eq 3 ] && [ "$PY_MINOR" -lt 11 ]; }; then
    echo "✘ Spark requires Python 3.11 or newer (detected Python ${PY_VERSION})."
    exit 1
fi

echo "✔ Detected Python ${PY_VERSION} (>= 3.11)"

# Create virtual environment if needed
if [ ! -d ".venv" ]; then
    echo "==> Creating virtual environment in .venv..."
    python3 -m venv .venv
else
    echo "==> Reusing existing virtual environment (.venv)..."
fi

# Activate virtual environment
source .venv/bin/activate

# Upgrade pip
echo "==> Upgrading pip..."
pip install --upgrade pip --quiet

# Install package in editable mode with development dependencies
echo "==> Installing spark_cli in editable mode..."
pip install -e ".[dev]" --quiet

# Install Playwright Chromium browser
echo "==> Installing Playwright Chromium browser binaries..."
playwright install chromium

# Create default ~/.spark directory and config if not present
python3 -c "from spark_cli.config import ensure_spark_home; ensure_spark_home()"

echo ""
echo "========================================================="
echo "⚡ Spark CLI Stage 1 installation completed successfully!"
echo "========================================================="
echo ""
echo "Next steps:"
echo "  1. Activate the virtual environment:"
echo "       source .venv/bin/activate"
echo ""
echo "  2. Configure your API keys (optional for Stage 1):"
echo "       cp .env.example .env"
echo "       # Edit .env and set GEMINI_API_KEY, ANTHROPIC_API_KEY, or OPENAI_API_KEY"
echo ""
echo "  3. Verify system readiness:"
echo "       spark doctor"
echo ""
echo "  4. Explore commands:"
echo "       spark --help"
echo "       spark config"
echo "       spark https://forms.google.com \"make a quiz form\""
echo "       pytest"
echo ""

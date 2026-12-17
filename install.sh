#!/usr/bin/env bash
# Spark CLI Installer & Uninstaller (Linux tested, macOS best-effort, WSL2 untested)
# Usage: ./install.sh [--yes] [--dry-run] [--dir PATH] [--no-ollama] [--no-optional] [--model NAME] [--uninstall]

set -euo pipefail

REPO_URL="${SPARK_REPO_URL:-https://github.com/OWNER/spark_cli}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

AUTO_YES=0
DRY_RUN=0
INSTALL_DIR="${HOME}/.local/share/spark-cli"
NO_OLLAMA=0
NO_OPTIONAL=0
OVERRIDE_MODEL=""
UNINSTALL=0

LAUNCHER_DIR="${HOME}/.local/bin"
LAUNCHER_PATH="${LAUNCHER_DIR}/spark"
SPARK_HOME_DIR="${SPARK_HOME:-${HOME}/.spark}"
LOG_FILE=""

_usage() {
    cat <<'EOF'
Spark CLI Installer

Usage:
  ./install.sh [OPTIONS]

Options:
  --yes, -y         Accept safe installation defaults without prompting (never runs sudo silently)
  --dry-run         Print the full detection & installation plan without modifying files
  --dir <path>      Installation directory for the venv (default: ~/.local/share/spark-cli)
  --no-ollama       Skip Ollama installation and model pulls
  --no-optional     Skip optional system tools (ffmpeg, libreoffice, tesseract, poppler)
  --model <name>    Override recommended main Ollama model (e.g. qwen2.5:3b-instruct)
  --uninstall       Remove Spark CLI venv and launcher (asks separately about ~/.spark & workspace)
  --help, -h        Show this help message
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --yes|-y)
            AUTO_YES=1
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --dir)
            if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                echo "Error: --dir requires a non-empty path." >&2
                exit 2
            fi
            INSTALL_DIR="$2"
            shift 2
            ;;
        --dir=*)
            INSTALL_DIR="${1#--dir=}"
            shift
            ;;
        --no-ollama)
            NO_OLLAMA=1
            shift
            ;;
        --no-optional)
            NO_OPTIONAL=1
            shift
            ;;
        --model)
            if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                echo "Error: --model requires a model name." >&2
                exit 2
            fi
            OVERRIDE_MODEL="$2"
            shift 2
            ;;
        --model=*)
            OVERRIDE_MODEL="${1#--model=}"
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --help|-h)
            _usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'. Run './install.sh --help' for supported flags." >&2
            exit 2
            ;;
    esac
done

VENV_DIR="${INSTALL_DIR}/venv"

_log() {
    local msg="$1"
    printf '%s\n' "$msg"
    if [ -n "$LOG_FILE" ] && [ "$DRY_RUN" -eq 0 ]; then
        printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$msg" >> "$LOG_FILE"
    fi
}

_die() {
    local msg="$1"
    local hint="${2:-}"
    printf '\n✘ Error: %s\n' "$msg" >&2
    if [ -n "$hint" ]; then
        printf '  Fix: %s\n' "$hint" >&2
    fi
    if [ -n "$LOG_FILE" ] && [ "$DRY_RUN" -eq 0 ]; then
        printf '[%s] ERROR: %s | Fix: %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$msg" "$hint" >> "$LOG_FILE"
    fi
    exit 1
}

_ask_yn() {
    local prompt="$1"
    local auto_default_yes="${2:-0}"
    if [ "$AUTO_YES" -eq 1 ] && [ "$auto_default_yes" -eq 1 ]; then
        return 0
    fi
    printf '%s' "$prompt"
    local ans=""
    if read -r ans; then
        case "$ans" in
            [yY]|[yY][eE][sS]) return 0 ;;
            *) return 1 ;;
        esac
    fi
    return 1
}

_detect_os() {
    local raw_os="${SPARK_MOCK_OS:-$(uname -s)}"
    case "$raw_os" in
        Linux*)  echo "linux" ;;
        Darwin*) echo "macos" ;;
        *)       echo "other" ;;
    esac
}

_detect_pkg_mgr() {
    if [ -n "${SPARK_MOCK_PKG_MGR:-}" ]; then
        echo "$SPARK_MOCK_PKG_MGR"
        return
    fi
    if command -v apt-get >/dev/null 2>&1; then
        echo "apt"
    elif command -v dnf >/dev/null 2>&1; then
        echo "dnf"
    elif command -v brew >/dev/null 2>&1; then
        echo "brew"
    else
        echo "none"
    fi
}

_detect_ram_gb() {
    if [ -n "${SPARK_MOCK_RAM_GB:-}" ]; then
        echo "$SPARK_MOCK_RAM_GB"
        return
    fi
    if [ -r /proc/meminfo ]; then
        awk '/MemTotal:/ { printf "%d", int(($2 + 524288) / 1048576) }' /proc/meminfo
    elif command -v sysctl >/dev/null 2>&1; then
        sysctl -n hw.memsize 2>/dev/null | awk '{ printf "%d", int(($1 + 536870912) / 1073741824) }'
    else
        echo "8"
    fi
}

_find_python() {
    local candidates=()
    if [ -n "${SPARK_PYTHON:-}" ]; then
        candidates=("$SPARK_PYTHON")
    else
        candidates=(python3 python3.12 python3.11)
    fi

    local best_bad=""
    local cand=""
    for cand in "${candidates[@]}"; do
        if ! command -v "$cand" >/dev/null 2>&1 && [ ! -x "$cand" ]; then
            continue
        fi
        local ver
        ver="$("$cand" -c 'import sys; print(f"{sys.version_info[0]}.{sys.version_info[1]}")' 2>/dev/null || true)"
        if [ -z "$ver" ]; then
            continue
        fi
        local maj="${ver%%.*}"
        local min="${ver#*.}"
        if [ "$maj" -gt 3 ] || { [ "$maj" -eq 3 ] && [ "$min" -ge 11 ]; }; then
            printf '%s|%s\n' "$cand" "$ver"
            return 0
        else
            best_bad="$cand ($ver)"
        fi
    done

    if [ -n "$best_bad" ]; then
        printf 'TOO_OLD|%s\n' "$best_bad"
    else
        printf 'MISSING|\n'
    fi
    return 1
}

_recommend_models() {
    local ram_gb="$1"
    if [ "$ram_gb" -lt 8 ]; then
        MAIN_MODEL="qwen2.5:3b-instruct"
        MAIN_SIZE="~2.0 GB"
        FAST_MODEL="qwen2.5:1.5b-instruct"
        FAST_SIZE="~1.0 GB"
    elif [ "$ram_gb" -le 16 ]; then
        MAIN_MODEL="qwen2.5:7b-instruct"
        MAIN_SIZE="~4.7 GB"
        FAST_MODEL="qwen2.5:1.5b-instruct"
        FAST_SIZE="~1.0 GB"
    else
        MAIN_MODEL="qwen2.5:14b-instruct"
        MAIN_SIZE="~9.0 GB"
        FAST_MODEL="qwen2.5:3b-instruct"
        FAST_SIZE="~2.0 GB"
    fi
    if [ -n "$OVERRIDE_MODEL" ]; then
        MAIN_MODEL="$OVERRIDE_MODEL"
        MAIN_SIZE="user-selected"
    fi
    EMBED_MODEL="nomic-embed-text"
    EMBED_SIZE="~274 MB"
}

_python_install_hint() {
    local pkg_mgr="$1"
    case "$pkg_mgr" in
        apt)  echo "sudo apt update && sudo apt install -y python3.11 python3.11-venv" ;;
        dnf)  echo "sudo dnf install -y python3.11" ;;
        brew) echo "brew install python@3.11" ;;
        *)    echo "Install Python 3.11 or newer from https://www.python.org/downloads/ and re-run ./install.sh" ;;
    esac
}

_run_uninstall() {
    printf '\n⚡ Spark CLI Uninstaller\n'
    printf '  Plan:\n'
    printf '    - Remove venv directory: %s\n' "$INSTALL_DIR"
    printf '    - Remove launcher script: %s\n' "$LAUNCHER_PATH"
    printf '    - Keep ~/.spark data, ~/Videos/spark workspace, and Ollama models unless you explicitly request removal.\n'

    if [ "$DRY_RUN" -eq 1 ]; then
        printf '\nDry run complete (--uninstall). No files were removed.\n'
        exit 0
    fi

    if [ "$AUTO_YES" -ne 1 ]; then
        if ! _ask_yn "Remove Spark CLI venv and launcher now? [y/N]: " 0; then
            printf 'Uninstall cancelled.\n'
            exit 0
        fi
    fi

    if [ -d "$INSTALL_DIR" ]; then
        rm -rf "$INSTALL_DIR"
        printf '✔ Removed install directory: %s\n' "$INSTALL_DIR"
    else
        printf '• Install directory already absent: %s\n' "$INSTALL_DIR"
    fi

    if [ -f "$LAUNCHER_PATH" ] || [ -L "$LAUNCHER_PATH" ]; then
        rm -f "$LAUNCHER_PATH"
        printf '✔ Removed launcher: %s\n' "$LAUNCHER_PATH"
    else
        printf '• Launcher already absent: %s\n' "$LAUNCHER_PATH"
    fi

    if [ -d "$SPARK_HOME_DIR" ]; then
        if _ask_yn "Also remove Spark config, profiles, and logs at '${SPARK_HOME_DIR}'? [y/N]: " 0; then
            rm -rf "$SPARK_HOME_DIR"
            printf '✔ Removed %s\n' "$SPARK_HOME_DIR"
        else
            printf '• Kept %s\n' "$SPARK_HOME_DIR"
        fi
    fi

    local ws_dir="${HOME}/Videos/spark"
    if [ -d "$ws_dir" ]; then
        if _ask_yn "Also remove your Spark workspace folder at '${ws_dir}'? [y/N]: " 0; then
            rm -rf "$ws_dir"
            printf '✔ Removed %s\n' "$ws_dir"
        else
            printf '• Kept %s\n' "$ws_dir"
        fi
    fi

    if command -v ollama >/dev/null 2>&1; then
        printf '• Ollama models are left untouched. To inspect/remove models manually: ollama list\n'
    fi
    printf '\n✔ Spark CLI uninstall complete.\n'
    exit 0
}

if [ "$UNINSTALL" -eq 1 ]; then
    _run_uninstall
fi

OS_KIND="$(_detect_os)"
PKG_MGR="$(_detect_pkg_mgr)"
RAM_GB="$(_detect_ram_gb)"
_recommend_models "$RAM_GB"

PY_CHECK=""
if ! PY_CHECK="$(_find_python)"; then
    PY_STATUS="${PY_CHECK%%|*}"
    PY_DETAIL="${PY_CHECK#*|}"
    HINT_CMD="$(_python_install_hint "$PKG_MGR")"
    if [ "$PY_STATUS" = "TOO_OLD" ]; then
        _die "Spark CLI requires Python >= 3.11 (found ${PY_DETAIL}). Python is never installed silently." "$HINT_CMD"
    else
        _die "Python >= 3.11 was not found on PATH. Python is never installed silently." "$HINT_CMD"
    fi
fi

PY_BIN="${PY_CHECK%%|*}"
PY_VER="${PY_CHECK#*|}"

if [ -f "${SCRIPT_DIR}/pyproject.toml" ]; then
    PKG_SOURCE="${SCRIPT_DIR}"
    SOURCE_DESC="Local repository checkout (${SCRIPT_DIR})"
else
    PKG_SOURCE="git+${REPO_URL}.git"
    SOURCE_DESC="GitHub repository (${REPO_URL})"
fi

cat <<EOF

⚡ Spark CLI Installer Plan
======================================================================
  Platform:       ${OS_KIND} (package manager: ${PKG_MGR})
                  Note: tested on Ubuntu; macOS best-effort; Windows via WSL2 only (untested); no warranty.
  Python:         ${PY_VER} (${PY_BIN})
  Detected RAM:   ~${RAM_GB} GB
  Install Dir:    ${INSTALL_DIR} (venv: ${VENV_DIR})
  Launcher:       ${LAUNCHER_PATH}
  Package Source: ${SOURCE_DESC}
  Browser:        Playwright Chromium
EOF

if [ "$NO_OPTIONAL" -eq 1 ]; then
    printf '  Optional Tools: Skipped (--no-optional)\n'
else
    printf '  Optional Tools: Prompt individually (ffmpeg, libreoffice, tesseract, poppler; sudo asked explicitly)\n'
fi

if [ "$NO_OLLAMA" -eq 1 ]; then
    printf '  Local Ollama:   Skipped (--no-ollama)\n'
else
    printf '  Local Ollama:   Offer install/pull if needed -> %s (%s), %s (%s), %s (%s)\n' \
        "$MAIN_MODEL" "$MAIN_SIZE" "$FAST_MODEL" "$FAST_SIZE" "$EMBED_MODEL" "$EMBED_SIZE"
fi
printf '  Install Log:    %s/install.log\n' "$SPARK_HOME_DIR"
printf '======================================================================\n\n'

if [ "$DRY_RUN" -eq 1 ]; then
    printf 'Dry run complete. No files were created or modified.\n'
    exit 0
fi

if [ "$AUTO_YES" -ne 1 ]; then
    if ! _ask_yn "Proceed with Spark CLI installation? [y/N]: " 1; then
        printf 'Installation cancelled before making any changes.\n'
        exit 0
    fi
fi

mkdir -p "$SPARK_HOME_DIR" "$INSTALL_DIR" "$LAUNCHER_DIR"
LOG_FILE="${SPARK_HOME_DIR}/install.log"
_log "Starting Spark CLI installation (OS=${OS_KIND}, PKG_MGR=${PKG_MGR}, Python=${PY_VER}, RAM=${RAM_GB}GB)"

# 1. Create or reuse virtualenv (idempotent)
if [ ! -x "${VENV_DIR}/bin/python" ]; then
    _log "==> Creating virtual environment at ${VENV_DIR}..."
    "$PY_BIN" -m venv "$VENV_DIR" || _die "Failed to create Python virtual environment at ${VENV_DIR}." "Ensure python3-venv is installed: $(_python_install_hint "$PKG_MGR")"
else
    _log "==> Reusing existing virtual environment at ${VENV_DIR}"
fi

# 2. Upgrade pip and install Spark CLI + docs/pdf dependencies
_log "==> Upgrading pip..."
"${VENV_DIR}/bin/python" -m pip install --upgrade pip --quiet || _die "pip upgrade failed." "Check network access and retry: ${VENV_DIR}/bin/python -m pip install --upgrade pip"

_log "==> Installing Spark CLI from ${SOURCE_DESC}..."
if ! "${VENV_DIR}/bin/python" -m pip install --upgrade "${PKG_SOURCE}[docs,pdf]" --quiet; then
    _log "Retrying core package install without optional [pdf] extras..."
    "${VENV_DIR}/bin/python" -m pip install --upgrade "${PKG_SOURCE}[docs]" --quiet \
        || _die "Failed to install Spark CLI into ${VENV_DIR}." "Check pip output or clone ${REPO_URL} and install from a clean shell."
fi

# 3. Install Playwright Chromium
_log "==> Installing Playwright Chromium..."
"${VENV_DIR}/bin/playwright" install chromium \
    || _die "Playwright Chromium installation failed." "Run manually: ${VENV_DIR}/bin/playwright install chromium"

# 4. Create launcher ~/.local/bin/spark
_log "==> Writing launcher script at ${LAUNCHER_PATH}..."
cat > "$LAUNCHER_PATH" <<EOF
#!/usr/bin/env bash
exec "${VENV_DIR}/bin/spark" "\$@"
EOF
chmod +x "$LAUNCHER_PATH"

# 5. Initialize ~/.spark home safely
"${VENV_DIR}/bin/python" -c "from spark_cli.config import ensure_spark_home; ensure_spark_home()" \
    || _die "Failed to initialize ${SPARK_HOME_DIR}." "Check write permissions on ${HOME}."

# 6. Optional OS tools (only with explicit consent & sudo notice)
_offer_optional_pkg() {
    local bin_name="$1"
    local apt_pkg="$2"
    local dnf_pkg="$3"
    local brew_pkg="$4"
    local label="$5"

    if command -v "$bin_name" >/dev/null 2>&1; then
        _log "✔ Optional tool '${label}' already installed."
        return 0
    fi
    if [ "$AUTO_YES" -eq 1 ]; then
        _log "• Skipping optional tool '${label}' during --yes install (install later: $(printf '%s' "$apt_pkg"))."
        return 0
    fi

    local cmd=""
    case "$PKG_MGR" in
        apt)  cmd="sudo apt-get install -y ${apt_pkg}" ;;
        dnf)  cmd="sudo dnf install -y ${dnf_pkg}" ;;
        brew) cmd="brew install ${brew_pkg}" ;;
        *)    _log "• Optional '${label}' missing; install via your package manager."; return 0 ;;
    esac

    if _ask_yn "Install optional tool '${label}' using: ${cmd} ? [y/N]: " 0; then
        _log "==> Running: ${cmd}"
        # shellcheck disable=SC2086
        $cmd || _log "⚠ Optional install failed for '${label}' (continuing anyway)."
    else
        _log "• Skipped optional tool '${label}'."
    fi
}

if [ "$NO_OPTIONAL" -eq 0 ]; then
    _offer_optional_pkg "ffmpeg" "ffmpeg" "ffmpeg" "ffmpeg" "ffmpeg (audio/video)"
    _offer_optional_pkg "libreoffice" "libreoffice" "libreoffice" "libreoffice" "LibreOffice (.docx -> .pdf)"
    _offer_optional_pkg "tesseract" "tesseract-ocr" "tesseract" "tesseract" "Tesseract OCR (scanned PDFs)"
    _offer_optional_pkg "pdftoppm" "poppler-utils" "poppler-utils" "poppler" "Poppler (PDF utilities)"
fi

# 7. Ollama install & model pull (consent required, never unattended sudo/curl-pipe)
if [ "$NO_OLLAMA" -eq 0 ]; then
    if ! command -v ollama >/dev/null 2>&1; then
        if [ "$OS_KIND" = "macos" ] && [ "$PKG_MGR" = "brew" ]; then
            OLLAMA_CMD="brew install ollama"
        else
            OLLAMA_CMD="curl -fsSL https://ollama.com/install.sh | sh"
        fi
        printf '\nOllama is not installed. Official command:\n  %s\n' "$OLLAMA_CMD"
        if _ask_yn "Run the official Ollama installer now? [y/N]: " 0; then
            _log "==> Installing Ollama..."
            if [ "$OS_KIND" = "macos" ] && [ "$PKG_MGR" = "brew" ]; then
                brew install ollama || _log "⚠ Ollama install failed; install later from https://ollama.com"
            else
                curl -fsSL https://ollama.com/install.sh | sh || _log "⚠ Ollama install failed; install later from https://ollama.com"
            fi
        else
            _log "• Skipped Ollama installation (--no-ollama or declined)."
        fi
    fi

    if command -v ollama >/dev/null 2>&1; then
        printf '\nRecommended models for ~%s GB RAM:\n' "$RAM_GB"
        printf '  1. Main chat/agent: %s (%s)\n' "$MAIN_MODEL" "$MAIN_SIZE"
        printf '  2. Fast helper:     %s (%s)\n' "$FAST_MODEL" "$FAST_SIZE"
        printf '  3. Embeddings:      %s (%s)\n' "$EMBED_MODEL" "$EMBED_SIZE"
        if _ask_yn "Pull these models via 'ollama pull' now? [y/N]: " 0; then
            for m in "$MAIN_MODEL" "$FAST_MODEL" "$EMBED_MODEL"; do
                _log "==> ollama pull ${m}..."
                ollama pull "$m" || _log "⚠ Could not pull '${m}' (ensure 'ollama serve' is running and retry: ollama pull ${m})."
            done
        else
            _log "• Skipped model downloads. Pull later with: ollama pull ${MAIN_MODEL} && ollama pull ${EMBED_MODEL}"
        fi
    fi
fi

# 8. PATH check (never edit ~/.bashrc without asking)
case ":${PATH}:" in
    *":${LAUNCHER_DIR}:"*)
        _log "✔ ${LAUNCHER_DIR} is already on PATH."
        ;;
    *)
        printf '\nℹ %s is not in your current PATH.\n' "$LAUNCHER_DIR"
        printf '  Add it with:\n    export PATH="$HOME/.local/bin:$PATH"\n'
        if [ "$AUTO_YES" -eq 0 ] && _ask_yn "Append 'export PATH=\"\$HOME/.local/bin:\$PATH\"' to ~/.bashrc? [y/N]: " 0; then
            printf '\nexport PATH="$HOME/.local/bin:$PATH"\n' >> "${HOME}/.bashrc"
            _log "✔ Added ~/.local/bin to ~/.bashrc (open a new shell or run: source ~/.bashrc)."
        fi
        ;;
esac

# 9. Optional workspace initialization
if [ "$AUTO_YES" -eq 0 ] && _ask_yn "Initialize your Spark workspace folder (~/Videos/spark) now? [y/N]: " 0; then
    "${VENV_DIR}/bin/spark" workspace init || _log "⚠ Workspace init skipped or cancelled."
fi

# 10. Verification summary
_log "==> Running 'spark selftest' and 'spark doctor'..."
SELFTEST_RC=0
"${VENV_DIR}/bin/spark" selftest || SELFTEST_RC=$?
"${VENV_DIR}/bin/spark" doctor || true

cat <<EOF

======================================================================
✔ Spark CLI installation finished!
  Launcher:    ${LAUNCHER_PATH}
  Venv:        ${VENV_DIR}
  Install log: ${LOG_FILE}

Next steps:
  1. Ensure ~/.local/bin is in PATH (run 'spark --help')
  2. Run guided setup:      spark setup
  3. Sign in to Google:     spark login google
  4. Start Spark session:   spark
======================================================================
EOF

if [ "$SELFTEST_RC" -ne 0 ]; then
    _log "⚠ spark selftest returned non-zero (${SELFTEST_RC}); review the table above."
fi
exit 0

# Installing Spark CLI on Windows (via WSL2)

> [!IMPORTANT]
> Spark CLI is developed and tested on **Ubuntu Linux** (macOS support is best-effort).
> **There is no native Windows installer.** On Windows, Spark CLI runs inside **WSL2 (Ubuntu)** — this path is **untested** and community feedback is welcome.

---

## Step 1: Enable WSL2 and Install Ubuntu

Open **PowerShell as Administrator** and run:

```powershell
wsl --install -d Ubuntu
```

Reboot Windows if prompted, then launch **Ubuntu** from the Start menu and create your Linux username and password.

---

## Step 2: Install Python 3.11+, Git, and Curl inside Ubuntu (WSL2)

Inside the Ubuntu WSL2 terminal:

```bash
sudo apt update
sudo apt install -y python3.11 python3.11-venv git curl
```

---

## Step 3: Clone and Inspect the Installer

```bash
git clone https://github.com/OWNER/spark_cli.git
cd spark_cli
less install.sh                # Review every step first
./install.sh --dry-run         # Preview the installation plan without changing anything
```

*(Replace `OWNER` with the repository owner from `site/config.js` / `pyproject.toml`.)*

---

## Step 4: Run the Installer

```bash
./install.sh
```

Ensure `~/.local/bin` is on your `PATH`:

```bash
export PATH="$HOME/.local/bin:$PATH"
spark selftest
spark doctor
```

---

## Step 5: GUI Browser & Local Ollama Notes (WSL2)

- **Headed browser login (`spark login google`):** Windows 11 with **WSLg** opens Chromium windows directly. On Windows 10 without WSLg, pass `--headless` for background runs or configure an X server.
- **Ollama:** Installing Ollama inside WSL2 keeps everything self-contained (`curl -fsSL https://ollama.com/install.sh | sh` after reviewing the command). Plan for at least **6–8 GB RAM** available to WSL2 (configure `.wslconfig` in your Windows user folder if needed).
- **No Warranty:** Websites (Google, Canva, YouTube) may change UI or block automated browsers at any time. Always use your own accounts responsibly and follow each site's terms of service.

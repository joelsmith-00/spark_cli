# Deploying the Spark CLI Website (GitHub Pages)

The static project website lives under `site/` (`index.html`, `styles.css`, `app.js`, `config.js`, `ai-prompt.txt`) and uses **zero third-party scripts, fonts, CDNs, or analytics**.

---

## 1. Pre-Publish Configuration (Privacy & Placeholder Replacement)

Before sharing your public repository or website, configure the public repository coordinates in three tracked files (never commit personal emails, private document links, or credentials):

1. **[`site/config.js`](../site/config.js):** Update `AUTHOR_NAME`, `REPO_URL` (`https://github.com/OWNER/spark_cli`), and `VERSION`.
2. **[`pyproject.toml`](../pyproject.toml):** Update `[project.urls]` (`Homepage`, `Repository`, `Issues`) to your public repository URL.
3. **[`README.md`](../README.md):** Replace `OWNER` in the quickstart `git clone` URL if desired.

Always run `spark audit-repo` before committing or making a repository public.

---

## 2. GitHub Repository & Pages Settings Checklist

Verify these settings in your GitHub repository (`https://github.com/OWNER/spark_cli/settings`):

1. **Visibility (Public):**
   - Go to **Settings -> General -> Danger Zone -> Change repository visibility** and ensure the repository is **Public** (required for GitHub Free Pages sites).
2. **GitHub Pages Source (GitHub Actions):**
   - Go to **Settings -> Pages -> Build and deployment -> Source** and select **GitHub Actions** (matching `.github/workflows/pages.yml`, `build_type: workflow`).
3. **Environment Deployment Branch Rule:**
   - Go to **Settings -> Environments -> `github-pages`** and ensure `main` is allowed under **Deployment branches and tags**.
4. **Actions Permissions:**
   - Go to **Settings -> Actions -> General** and confirm workflows have read/write permissions as requested by workflow `permissions:` blocks (`pages: write`, `id-token: write`, `contents: read`).

---

## 3. Automated Workflows

| Workflow File | Trigger | What It Verifies / Publishes |
| :--- | :--- | :--- |
| [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) | Push modifying `site/**` or `pages.yml`, or `workflow_dispatch` | Configures Pages, checks required files in `site/`, uploads artifact, and deploys to `https://OWNER.github.io/spark_cli/` |
| [`.github/workflows/install-test.yml`](../.github/workflows/install-test.yml) | Push / PR to `main`, or `workflow_dispatch` | Runs clean-room `./install.sh` check (`scripts/fresh_install_test.sh`) plus Python 3.11 & 3.12 test matrix |
| [`.github/workflows/ci.yml`](../.github/workflows/ci.yml) | Push / PR to `main` | Runs offline pytest suite (`-m "not live"`) and `spark audit-repo --no-history` |

---

## 4. Triggering & Verifying Deployment

You can trigger the Pages deployment from the GitHub Actions UI (**Actions -> Deploy Static Site to GitHub Pages -> Run workflow**) or via GitHub CLI:

```bash
gh workflow run pages.yml --ref main
gh run list --workflow pages.yml --limit 3
```

Once the workflow completes with a green check, verify the deployed site returns `HTTP 200`:

```bash
curl -sI https://OWNER.github.io/spark_cli/
```

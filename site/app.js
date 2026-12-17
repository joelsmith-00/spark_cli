/* Spark CLI Static Site Interactions (Zero External Requests) */
(function () {
  "use strict";

  const cfg = window.SPARK_SITE_CONFIG || {
    AUTHOR_NAME: "OWNER",
    REPO_URL: "https://github.com/OWNER/spark_cli",
    VERSION: "1.0.0",
  };

  const prefersReduced =
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // 1. Bind REPO_URL / AUTHOR_NAME / VERSION cleanly from single config + version.json
  function bindConfigLinks() {
    const repoBase = String(cfg.REPO_URL || "https://github.com/OWNER/spark_cli").replace(/\/+$/, "");
    document.querySelectorAll("[data-repo-href]").forEach((el) => {
      const suffix = el.getAttribute("data-repo-href") || "";
      el.setAttribute("href", repoBase + suffix);
    });
    document.querySelectorAll("[data-repo-clone]").forEach((el) => {
      el.textContent = el.textContent.replace(/https:\/\/github\.com\/OWNER\/spark_cli/g, repoBase);
    });
    const authorEl = document.getElementById("site-author");
    if (authorEl) {
      authorEl.textContent = cfg.AUTHOR_NAME || "OWNER";
    }
    const verEl = document.getElementById("site-version");
    if (verEl && cfg.VERSION) {
      verEl.textContent = "v" + String(cfg.VERSION).replace(/^v/, "");
    }
    fetch("./version.json")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data && data.version && verEl) {
          verEl.textContent = "v" + String(data.version).replace(/^v/, "");
        }
      })
      .catch(() => {});
  }

  // 2. Theme toggle (system / light / dark)
  function initThemeToggle() {
    const root = document.documentElement;
    const btn = document.getElementById("theme-toggle");
    if (!btn) return;
    const saved = localStorage.getItem("spark_site_theme");
    if (saved === "light" || saved === "dark") {
      root.setAttribute("data-theme", saved);
      btn.setAttribute("aria-pressed", String(saved === "light"));
      btn.textContent = saved === "light" ? "Theme: Light" : "Theme: Dark";
    }
    btn.addEventListener("click", () => {
      const cur = root.getAttribute("data-theme");
      const systemLight =
        window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches;
      const isCurrentlyLight = cur ? cur === "light" : systemLight;
      const next = isCurrentlyLight ? "dark" : "light";
      root.setAttribute("data-theme", next);
      localStorage.setItem("spark_site_theme", next);
      btn.setAttribute("aria-pressed", String(next === "light"));
      btn.textContent = next === "light" ? "Theme: Light" : "Theme: Dark";
    });
  }

  // 3. Load canonical AI install prompt from site/ai-prompt.txt
  function loadAiPrompt() {
    const codeEl = document.getElementById("ai-prompt-text");
    if (!codeEl) return;
    fetch("./ai-prompt.txt")
      .then((r) => (r.ok ? r.text() : ""))
      .then((txt) => {
        if (txt && txt.trim()) {
          codeEl.textContent = txt.trim();
        }
      })
      .catch(() => {});
  }

  // 4. Copy buttons
  function copyText(txt, btn) {
    if (!txt) return;
    const done = () => {
      const orig = btn.textContent;
      btn.textContent = "Copied!";
      window.setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(txt).then(done).catch(() => fallbackCopy(txt, done));
    } else {
      fallbackCopy(txt, done);
    }
  }

  function fallbackCopy(txt, cb) {
    const ta = document.createElement("textarea");
    ta.value = txt;
    ta.setAttribute("readonly", "");
    ta.style.position = "absolute";
    ta.style.left = "-9999px";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_) {}
    document.body.removeChild(ta);
    cb();
  }

  function initCopyButtons() {
    document.querySelectorAll("[data-copy-target]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const id = btn.getAttribute("data-copy-target");
        const target = id ? document.getElementById(id) : null;
        if (target) {
          copyText(target.textContent || "", btn);
        }
      });
    });
  }

  // 5. OS Install Tabs (accessible keyboard + click)
  function initOsTabs() {
    const tabBtns = Array.from(document.querySelectorAll('[role="tab"]'));
    const panels = Array.from(document.querySelectorAll('[role="tabpanel"]'));
    if (!tabBtns.length) return;

    function activate(tabId) {
      tabBtns.forEach((b) => {
        const active = b.id === tabId;
        b.setAttribute("aria-selected", String(active));
        b.tabIndex = active ? 0 : -1;
      });
      panels.forEach((p) => {
        p.hidden = p.getAttribute("aria-labelledby") !== tabId;
      });
    }

    tabBtns.forEach((b, idx) => {
      b.addEventListener("click", () => activate(b.id));
      b.addEventListener("keydown", (ev) => {
        if (ev.key === "ArrowRight") {
          const nxt = tabBtns[(idx + 1) % tabBtns.length];
          nxt.focus();
          activate(nxt.id);
        } else if (ev.key === "ArrowLeft") {
          const prv = tabBtns[(idx - 1 + tabBtns.length) % tabBtns.length];
          prv.focus();
          activate(prv.id);
        }
      });
    });
  }

  // 6. Animated Terminal Demo (fake-data scenarios, pausable, respects reduced motion)
  const DEMO_SCENARIOS = [
    {
      label: "Google Form",
      cmd: 'spark form build "Workshop Feedback Quiz" --questions 3 --yes',
      lines: [
        "⚡ Routing -> google-form (local Ollama planning)",
        "[1/4] Generating strict-JSON questions (fake topic)...",
        "[2/4] Opening forms.new & dismissing overlays...",
        "[3/4] Adding 3 questions + Answer Key verified",
        "✔ Form ready: Edit link printed locally only (preview mode)",
      ],
    },
    {
      label: "Draft Letter",
      cmd: 'spark letter "leave letter to my MD for 12 December" --local',
      lines: [
        "⚡ Approved Leave Letter (Test Person -> Managing Director)",
        "   Date: 12 December 2026 | Salutation: Dear Sir/Madam,",
        "   Approve plan & generate A4 DOCX + PDF? [y/n]: y",
        "✔ Saved -> ~/Videos/spark/outputs/letters/Leave_Letter.docx",
      ],
    },
    {
      label: "File Index",
      cmd: 'spark where "quarterly architecture report" --ext pdf',
      lines: [
        "⚡ Local SQLite FTS5 + semantic rerank (allowlisted only)",
        "   1. quarterly_architecture_report.pdf  (~/Videos/spark/pdf)",
        "   Size: 420 KB · Updated: 2026-12-10 · Local index: fresh",
      ],
    },
  ];

  function initTerminalDemo() {
    const out = document.getElementById("demo-terminal-output");
    const pauseBtn = document.getElementById("demo-pause-btn");
    const nextBtn = document.getElementById("demo-next-btn");
    if (!out) return;

    let scenarioIdx = 0;
    let charIdx = 0;
    let lineIdx = -1;
    let paused = prefersReduced;
    let timerId = null;

    function fullTextFor(s) {
      return "$ " + s.cmd + "\n" + s.lines.join("\n");
    }

    function renderInstant() {
      out.textContent = fullTextFor(DEMO_SCENARIOS[scenarioIdx]);
    }

    function updatePauseButton() {
      if (pauseBtn) {
        pauseBtn.textContent = paused ? "Resume" : "Pause";
        pauseBtn.setAttribute("aria-pressed", String(paused));
      }
    }

    function tick() {
      if (paused) return;
      const sc = DEMO_SCENARIOS[scenarioIdx];
      if (lineIdx === -1) {
        if (charIdx <= sc.cmd.length) {
          out.textContent = "$ " + sc.cmd.slice(0, charIdx) + "_";
          charIdx += 2;
          timerId = window.setTimeout(tick, 45);
        } else {
          lineIdx = 0;
          timerId = window.setTimeout(tick, 220);
        }
        return;
      }
      if (lineIdx < sc.lines.length) {
        const shown = sc.lines.slice(0, lineIdx + 1).join("\n");
        out.textContent = "$ " + sc.cmd + "\n" + shown;
        lineIdx += 1;
        timerId = window.setTimeout(tick, 320);
        return;
      }
      timerId = window.setTimeout(() => {
        scenarioIdx = (scenarioIdx + 1) % DEMO_SCENARIOS.length;
        charIdx = 0;
        lineIdx = -1;
        tick();
      }, 1700);
    }

    if (pauseBtn) {
      pauseBtn.addEventListener("click", () => {
        paused = !paused;
        updatePauseButton();
        if (timerId) window.clearTimeout(timerId);
        if (!paused) {
          tick();
        } else {
          renderInstant();
        }
      });
    }
    if (nextBtn) {
      nextBtn.addEventListener("click", () => {
        if (timerId) window.clearTimeout(timerId);
        scenarioIdx = (scenarioIdx + 1) % DEMO_SCENARIOS.length;
        charIdx = 0;
        lineIdx = -1;
        if (paused) {
          renderInstant();
        } else {
          tick();
        }
      });
    }

    updatePauseButton();
    if (prefersReduced) {
      renderInstant();
    } else {
      tick();
    }
  }

  // 7. Pipeline SVG & First-run checklist step highlight + Scroll reveal
  function initVisualAnimations() {
    const cards = Array.from(document.querySelectorAll(".reveal-card"));
    if (prefersReduced || !("IntersectionObserver" in window)) {
      cards.forEach((c) => c.classList.add("reveal-visible"));
    } else {
      cards.forEach((c) => c.classList.add("reveal-pending"));
      const io = new IntersectionObserver(
        (entries) => {
          entries.forEach((e) => {
            if (e.isIntersecting) {
              e.target.classList.remove("reveal-pending");
              e.target.classList.add("reveal-visible");
              io.unobserve(e.target);
            }
          });
        },
        { threshold: 0.1 }
      );
      cards.forEach((c) => io.observe(c));
    }

    if (!prefersReduced) {
      const nodes = Array.from(document.querySelectorAll(".pipe-node"));
      if (nodes.length) {
        let idx = 0;
        window.setInterval(() => {
          nodes.forEach((n, i) => n.classList.toggle("is-active", i === idx));
          idx = (idx + 1) % nodes.length;
        }, 900);
      }

      const steps = Array.from(document.querySelectorAll(".checklist li"));
      if (steps.length) {
        let sIdx = 0;
        window.setInterval(() => {
          steps.forEach((el, i) => el.classList.toggle("is-highlighted", i === sIdx));
          sIdx = (sIdx + 1) % steps.length;
        }, 1200);
      }
    }
  }

  bindConfigLinks();
  initThemeToggle();
  loadAiPrompt();
  initCopyButtons();
  initOsTabs();
  initTerminalDemo();
  initVisualAnimations();
})();

"""Self-contained single-file HTML run and batch reports."""

from __future__ import annotations

import base64
from datetime import datetime
import html
from io import BytesIO
import json
from pathlib import Path
from typing import Any, Optional

from spark_cli.agent.runlog import load_run
from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.queue.engine import load_queue
from spark_cli.safety.audit import read_audit_log
from spark_cli.safety.secrets import redact_secrets


def get_reports_dir() -> Path:
    """Return ~/.spark/reports/ and ensure it exists."""
    ensure_spark_home()
    reports_dir = get_spark_home() / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    return reports_dir


def _esc(val: Any) -> str:
    return html.escape(redact_secrets(str(val if val is not None else "")))


def _thumbnail_data_uri(img_path: Path, max_width: int = 640) -> Optional[str]:
    """Read image and encode a downscaled base64 JPEG data URI (offline, inline)."""
    if not img_path.exists():
        return None
    raw = img_path.read_bytes()
    if not raw:
        return None
    encoded = raw
    try:
        from PIL import Image

        with Image.open(BytesIO(raw)) as im:
            rgb = im.convert("RGB")
            if rgb.width > max_width:
                ratio = max_width / float(rgb.width)
                new_h = max(1, int(round(rgb.height * ratio)))
                rgb = rgb.resize((max_width, new_h), Image.Resampling.LANCZOS)
            out_buf = BytesIO()
            rgb.save(out_buf, format="JPEG", quality=68, optimize=True)
            encoded = out_buf.getvalue()
    except Exception:
        encoded = raw
    b64 = base64.b64encode(encoded).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


_SHARED_CSS = """
:root {
  --bg: #0f111a;
  --panel: #161926;
  --border: #3b2d66;
  --text: #e6e8f0;
  --muted: #9aa0b4;
  --cyan: #00e5ff;
  --purple: #8a5cff;
  --yellow: #ffe600;
  --green: #2ee59d;
  --red: #ff5c7a;
  --orange: #ff9f43;
}
* { box-sizing: border-box; }
body {
  margin: 0;
  padding: 24px;
  background: var(--bg);
  color: var(--text);
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
  line-height: 1.5;
}
.container { max-width: 1080px; margin: 0 auto; }
.header {
  background: linear-gradient(135deg, rgba(0,229,255,0.10), rgba(138,92,255,0.16));
  border: 1px solid var(--purple);
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 20px;
}
.title-row { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 12px; align-items: center; }
h1 { margin: 0; font-size: 1.45rem; color: var(--cyan); }
.badge {
  display: inline-block;
  padding: 4px 10px;
  border-radius: 999px;
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
}
.badge.ok { background: rgba(46,229,157,0.15); color: var(--green); border: 1px solid var(--green); }
.badge.fail { background: rgba(255,92,122,0.15); color: var(--red); border: 1px solid var(--red); }
.badge.warn { background: rgba(255,159,67,0.15); color: var(--orange); border: 1px solid var(--orange); }
.badge.info { background: rgba(0,229,255,0.12); color: var(--cyan); border: 1px solid var(--cyan); }
.meta-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
  gap: 12px;
  margin-top: 16px;
}
.meta-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 10px 14px;
}
.meta-label { color: var(--muted); font-size: 0.75rem; text-transform: uppercase; letter-spacing: 0.04em; }
.meta-val { font-size: 0.96rem; font-weight: 600; word-break: break-word; margin-top: 2px; }
.toolbar {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  margin: 18px 0;
}
button {
  background: var(--panel);
  color: var(--text);
  border: 1px solid var(--purple);
  border-radius: 8px;
  padding: 7px 14px;
  cursor: pointer;
  font-weight: 600;
  font-size: 0.85rem;
}
button:hover, button.active {
  background: var(--purple);
  color: #ffffff;
}
.section-title { color: var(--yellow); font-size: 1.05rem; margin: 22px 0 10px; }
.step-card {
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 12px;
  padding: 14px 16px;
  margin-bottom: 12px;
}
.step-head { display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; align-items: center; }
.step-title { font-weight: 700; color: var(--cyan); }
.step-meta { color: var(--muted); font-size: 0.84rem; }
.shot-thumb {
  margin-top: 10px;
  max-width: 100%;
  max-height: 280px;
  border-radius: 8px;
  border: 1px solid var(--border);
  cursor: zoom-in;
}
table { width: 100%; border-collapse: collapse; background: var(--panel); border-radius: 10px; overflow: hidden; }
th, td { padding: 10px 12px; border-bottom: 1px solid var(--border); text-align: left; font-size: 0.88rem; vertical-align: top; }
th { color: var(--yellow); background: rgba(138,92,255,0.14); }
code, pre {
  background: #0b0d14;
  color: var(--cyan);
  padding: 2px 6px;
  border-radius: 5px;
  font-size: 0.84rem;
}
#lightbox {
  display: none;
  position: fixed;
  inset: 0;
  background: rgba(5, 7, 12, 0.9);
  align-items: center;
  justify-content: center;
  z-index: 9999;
  padding: 24px;
}
#lightbox img { max-width: 95vw; max-height: 92vh; border-radius: 10px; border: 2px solid var(--cyan); }
"""

_SHARED_JS = """
function filterCards(status) {
  document.querySelectorAll('[data-status]').forEach(function(el) {
    if (status === 'all' || el.getAttribute('data-status') === status) {
      el.style.display = '';
    } else {
      el.style.display = 'none';
    }
  });
  document.querySelectorAll('.filter-btn').forEach(function(btn) {
    btn.classList.toggle('active', btn.getAttribute('data-filter') === status);
  });
}
function copySummary() {
  var el = document.getElementById('summary-plain');
  var btn = document.getElementById('copy-btn');
  if (!el) return;
  var text = el.value;
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(text).then(function() {
      if (btn) btn.textContent = 'Copied!';
      setTimeout(function(){ if (btn) btn.textContent = 'Copy Summary'; }, 1800);
    });
  } else {
    el.style.display = 'block';
    el.select();
    document.execCommand('copy');
    el.style.display = 'none';
    if (btn) btn.textContent = 'Copied!';
    setTimeout(function(){ if (btn) btn.textContent = 'Copy Summary'; }, 1800);
  }
}
function openLightbox(src) {
  var box = document.getElementById('lightbox');
  var img = document.getElementById('lightbox-img');
  if (box && img) {
    img.src = src;
    box.style.display = 'flex';
  }
}
function closeLightbox() {
  var box = document.getElementById('lightbox');
  if (box) box.style.display = 'none';
}
"""


def generate_run_report(run_id: str, out_path: Optional[Path] = None) -> Path:
    """Generate a self-contained single-file HTML report for a saved run."""
    data = load_run(run_id)
    run_dir = Path(data["run_dir"])
    task_info = data.get("task", {})
    result_info = data.get("result", {})
    steps = data.get("steps", [])
    audit_entries = read_audit_log(run_id=run_id)

    success = result_info.get("success")
    badge_cls = "ok" if success is True else ("fail" if success is False else "warn")
    badge_txt = "Success" if success is True else ("Failed" if success is False else "Incomplete")

    task_text = redact_secrets(str(task_info.get("task", "")))
    result_text = redact_secrets(str(result_info.get("result_text", "")))
    final_url = redact_secrets(str(result_info.get("final_url") or task_info.get("url") or ""))
    duration_s = float(result_info.get("duration_s", 0.0) or 0.0)
    steps_count = int(result_info.get("steps", len(steps)) or 0)
    model_str = f"{task_info.get('provider', '')} / {task_info.get('model', '')}".strip(" /")

    plain_summary = "\n".join(
        [
            f"Spark Run Report: {run_id}",
            f"Status: {badge_txt}",
            f"Task: {task_text}",
            f"Steps: {steps_count} | Duration: {duration_s:.1f}s",
            f"Final URL: {final_url}",
            f"Result: {result_text}",
        ]
    )

    step_cards_html: list[str] = []
    for st in steps:
        act = st.get("action") or {}
        res = st.get("result") or {}
        ok = bool(res.get("ok"))
        st_status = "ok" if ok else "fail"
        st_badge = '<span class="badge ok">OK</span>' if ok else '<span class="badge fail">FAIL</span>'
        act_name = act.get("action") or "note"
        act_preview = redact_secrets(json.dumps(act)) if act else ""
        shot_html = ""
        shot_name = st.get("screenshot")
        if shot_name:
            uri = _thumbnail_data_uri(run_dir / str(shot_name))
            if uri:
                shot_html = (
                    f'<div><img class="shot-thumb" src="{uri}" '
                    f'alt="Step {_esc(st.get("step"))} screenshot" '
                    f'onclick="openLightbox(this.src)" /></div>'
                )
        thought_html = (
            f'<div class="step-meta">Thought: {_esc(st.get("thought"))}</div>'
            if st.get("thought")
            else ""
        )
        act_code_html = (
            f'<div style="margin-top:6px;"><code>{_esc(act_preview)}</code></div>'
            if act_preview
            else ""
        )
        step_cards_html.append(
            f'<div class="step-card" data-status="{st_status}">'
            f'  <div class="step-head">'
            f'    <div class="step-title">Step {_esc(st.get("step"))} · {_esc(act_name)}</div>'
            f'    <div>{st_badge} <span class="step-meta">{_esc(st.get("duration_s", 0))}s</span></div>'
            f'  </div>'
            f'  <div style="margin-top:6px;">{_esc(res.get("message", ""))}</div>'
            f'  {thought_html}'
            f'  {act_code_html}'
            f'  {shot_html}'
            f'</div>'
        )

    audit_rows: list[str] = []
    for au in audit_entries:
        lvl = str(au.get("risk_level", "SAFE")).upper()
        cls = "fail" if lvl in ("DANGEROUS", "BLOCKED") else ("warn" if lvl == "CAUTION" else "info")
        audit_rows.append(
            "<tr>"
            f"<td>{_esc(au.get('time', ''))}</td>"
            f'<td><span class="badge {cls}">{_esc(lvl)}</span></td>'
            f"<td>{_esc(au.get('decision', ''))}</td>"
            f"<td><code>{_esc(au.get('action', ''))}</code></td>"
            f"<td>{_esc(au.get('reason', ''))}</td>"
            "</tr>"
        )

    audit_section = (
        f'<h2 class="section-title">Safety & Audit Decisions ({len(audit_rows)})</h2>'
        f'<table><thead><tr><th>Time</th><th>Risk</th><th>Decision</th><th>Action</th><th>Reason</th></tr></thead>'
        f'<tbody>{"".join(audit_rows)}</tbody></table>'
        if audit_rows
        else '<h2 class="section-title">Safety & Audit Decisions</h2><p class="step-meta">No audit entries logged for this run.</p>'
    )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spark Run Report · {_esc(run_id)}</title>
  <style>{_SHARED_CSS}</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="title-row">
        <h1>⚡ Spark CLI Run Report</h1>
        <span class="badge {badge_cls}">{_esc(badge_txt)}</span>
      </div>
      <div class="step-meta" style="margin-top:6px;">Run ID: <code>{_esc(run_id)}</code> · Generated {_esc(datetime.now().isoformat(timespec="seconds"))}</div>
      <div class="meta-grid">
        <div class="meta-card"><div class="meta-label">Task</div><div class="meta-val">{_esc(task_text)}</div></div>
        <div class="meta-card"><div class="meta-label">Result</div><div class="meta-val">{_esc(result_text or "(none)")}</div></div>
        <div class="meta-card"><div class="meta-label">Steps / Duration</div><div class="meta-val">{steps_count} steps · {duration_s:.1f}s</div></div>
        <div class="meta-card"><div class="meta-label">Model</div><div class="meta-val">{_esc(model_str or "default")}</div></div>
        <div class="meta-card"><div class="meta-label">Final URL</div><div class="meta-val">{_esc(final_url or "-")}</div></div>
      </div>
    </div>

    <div class="toolbar">
      <button class="filter-btn active" data-filter="all" onclick="filterCards('all')">All Steps ({len(steps)})</button>
      <button class="filter-btn" data-filter="ok" onclick="filterCards('ok')">OK</button>
      <button class="filter-btn" data-filter="fail" onclick="filterCards('fail')">Failed</button>
      <button id="copy-btn" onclick="copySummary()">Copy Summary</button>
    </div>
    <textarea id="summary-plain" style="display:none;" readonly>{_esc(plain_summary)}</textarea>

    <h2 class="section-title">Step Timeline</h2>
    {"".join(step_cards_html) if step_cards_html else '<p class="step-meta">No individual steps recorded.</p>'}

    {audit_section}
  </div>
  <div id="lightbox" onclick="closeLightbox()"><img id="lightbox-img" alt="Expanded step screenshot" /></div>
  <script>{_SHARED_JS}</script>
</body>
</html>
"""

    target = out_path or (get_reports_dir() / f"{run_id}.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(doc, encoding="utf-8")
    return target


def generate_batch_report(queue_id: str, out_path: Optional[Path] = None) -> Path:
    """Generate a self-contained single-file HTML report for a batch queue."""
    queue = load_queue(queue_id)
    counts = queue.counts()
    audit_entries = read_audit_log(run_id=queue_id)

    badge_cls = "ok" if queue.status == "completed" else ("fail" if queue.status == "stopped" else "warn")
    total_dur = sum(float(j.duration_s or 0.0) for j in queue.jobs)

    plain_summary = "\n".join(
        [
            f"Spark Batch Report: {queue.queue_id} ({queue.name or queue.kind})",
            f"Status: {queue.status}",
            f"Done: {counts['done']} | Failed: {counts['failed']} | Pending: {counts['pending']} | Skipped: {counts['skipped']}",
            f"Duration: {total_dur:.1f}s",
        ]
    )

    rows_html: list[str] = []
    for idx, job in enumerate(queue.jobs, 1):
        st = job.status
        row_filter = "ok" if st == "done" else ("fail" if st == "failed" else "other")
        st_cls = "ok" if st == "done" else ("fail" if st == "failed" else "warn")
        title = str(job.payload.get("task") or job.payload.get("title") or job.id)
        target_url = str(job.payload.get("url") or "")
        run_id_val = str((job.result or {}).get("run_id") or "")
        msg = str((job.result or {}).get("message") or job.error or "")
        rows_html.append(
            f'<tr data-status="{row_filter}">'
            f"<td>{idx}</td>"
            f"<td><code>{_esc(job.id)}</code></td>"
            f"<td>{_esc(title)}</td>"
            f"<td>{_esc(target_url)}</td>"
            f'<td><span class="badge {st_cls}">{_esc(st)}</span></td>'
            f"<td><code>{_esc(run_id_val or '-')}</code></td>"
            f"<td>{float(job.duration_s or 0.0):.1f}s</td>"
            f"<td>{_esc(msg)}</td>"
            "</tr>"
        )

    audit_rows: list[str] = []
    for au in audit_entries:
        audit_rows.append(
            "<tr>"
            f"<td>{_esc(au.get('time', ''))}</td>"
            f"<td>{_esc(au.get('risk_level', ''))}</td>"
            f"<td>{_esc(au.get('decision', ''))}</td>"
            f"<td><code>{_esc(au.get('action', ''))}</code></td>"
            f"<td>{_esc(au.get('reason', ''))}</td>"
            "</tr>"
        )

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Spark Batch Report · {_esc(queue.queue_id)}</title>
  <style>{_SHARED_CSS}</style>
</head>
<body>
  <div class="container">
    <div class="header">
      <div class="title-row">
        <h1>⚡ Spark CLI Batch Report</h1>
        <span class="badge {badge_cls}">{_esc(queue.status)}</span>
      </div>
      <div class="step-meta" style="margin-top:6px;">Queue ID: <code>{_esc(queue.queue_id)}</code> · Name: {_esc(queue.name or queue.kind)}</div>
      <div class="meta-grid">
        <div class="meta-card"><div class="meta-label">Total Jobs</div><div class="meta-val">{counts['total']}</div></div>
        <div class="meta-card"><div class="meta-label">Completed</div><div class="meta-val" style="color:var(--green)">{counts['done']}</div></div>
        <div class="meta-card"><div class="meta-label">Failed</div><div class="meta-val" style="color:var(--red)">{counts['failed']}</div></div>
        <div class="meta-card"><div class="meta-label">Total Duration</div><div class="meta-val">{total_dur:.1f}s</div></div>
      </div>
    </div>

    <div class="toolbar">
      <button class="filter-btn active" data-filter="all" onclick="filterCards('all')">All ({counts['total']})</button>
      <button class="filter-btn" data-filter="ok" onclick="filterCards('ok')">Done ({counts['done']})</button>
      <button class="filter-btn" data-filter="fail" onclick="filterCards('fail')">Failed ({counts['failed']})</button>
      <button id="copy-btn" onclick="copySummary()">Copy Summary</button>
    </div>
    <textarea id="summary-plain" style="display:none;" readonly>{_esc(plain_summary)}</textarea>

    <h2 class="section-title">Batch Jobs</h2>
    <table>
      <thead><tr><th>#</th><th>Job ID</th><th>Task</th><th>URL</th><th>Status</th><th>Run ID</th><th>Duration</th><th>Summary / Error</th></tr></thead>
      <tbody>{"".join(rows_html)}</tbody>
    </table>

    {"<h2 class='section-title'>Audit Decisions</h2><table><thead><tr><th>Time</th><th>Risk</th><th>Decision</th><th>Action</th><th>Reason</th></tr></thead><tbody>" + "".join(audit_rows) + "</tbody></table>" if audit_rows else ""}
  </div>
  <script>{_SHARED_JS}</script>
</body>
</html>
"""

    target = out_path or (get_reports_dir() / f"batch_{queue.queue_id}.html")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(doc, encoding="utf-8")
    return target

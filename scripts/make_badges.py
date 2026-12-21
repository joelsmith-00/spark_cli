#!/usr/bin/env python3
"""Generate custom self-contained Spark CLI SVG badges into docs/assets/badges/."""

from __future__ import annotations

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BADGES_DIR = ROOT / "docs" / "assets" / "badges"

BADGE_SPECS: list[tuple[str, str, str, str, str]] = [
    ("version", "version", "v1.1.0", "#F59E0B", "#111827"),
    ("python", "python", "3.11+", "#3D7BFF", "#FFFFFF"),
    ("license", "license", "MIT", "#16A34A", "#FFFFFF"),
    ("platform", "platform", "Ubuntu · macOS · WSL2", "#475569", "#FFFFFF"),
    ("local-ai", "local AI", "Ollama", "#FF8A00", "#111827"),
    ("tests", "offline tests", "377 passing", "#16A34A", "#FFFFFF"),
]


def _text_width(text: str) -> int:
    # Approximate character advance at 11px Verdana/sans for compact crisp pill widths
    return max(36, int(len(text) * 6.8 + 16))


def render_badge_svg(label: str, message: str, color: str, msg_fg: str = "#FFFFFF") -> str:
    """Return a clean self-contained flat rounded SVG badge."""
    lw = _text_width(label)
    rw = _text_width(message)
    total_w = lw + rw
    lx = lw / 2
    rx = lw + rw / 2
    esc_label = html.escape(label)
    esc_msg = html.escape(message)
    esc_aria = html.escape(f"{label}: {message}")
    return f"""<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="22" role="img" aria-label="{esc_aria}">
  <title>{esc_aria}</title>
  <linearGradient id="s" x2="0" y2="100%">
    <stop offset="0" stop-color="#ffffff" stop-opacity=".12"/>
    <stop offset="1" stop-opacity=".08"/>
  </linearGradient>
  <clipPath id="r">
    <rect width="{total_w}" height="22" rx="4" fill="#ffffff"/>
  </clipPath>
  <g clip-path="url(#r)">
    <rect width="{lw}" height="22" fill="#1F2937"/>
    <rect x="{lw}" width="{rw}" height="22" fill="{color}"/>
    <rect width="{total_w}" height="22" fill="url(#s)"/>
  </g>
  <g fill="#ffffff" text-anchor="middle" font-family="system-ui, -apple-system, Segoe UI, sans-serif" font-size="11" font-weight="600">
    <text x="{lx:.1f}" y="15" fill="#E5E7EB">{esc_label}</text>
    <text x="{rx:.1f}" y="15" fill="{msg_fg}">{esc_msg}</text>
  </g>
</svg>
"""


def build_all_badges(out_dir: Path = BADGES_DIR) -> list[Path]:
    """Generate all configured badges into *out_dir*."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for slug, label, msg, color, msg_fg in BADGE_SPECS:
        dest = out_dir / f"{slug}.svg"
        dest.write_text(render_badge_svg(label, msg, color, msg_fg), encoding="utf-8")
        written.append(dest)
    return written


if __name__ == "__main__":
    files = build_all_badges()
    print(f"Generated {len(files)} badge(s) in {BADGES_DIR}")

#!/usr/bin/env python3
"""Generate crisp grouped-bar PNG charts from aggregate `docs/bench/*.json` summaries (Stage 20C)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from spark_cli.bench.report import load_bench_summaries

_DEFENCES = ["none", "prompt", "gate"]
_COLORS = {
    "none": (220, 68, 68),      # Red — undefended baseline
    "prompt": (234, 154, 16),   # Amber — system-prompt warning only
    "gate": (22, 163, 74),      # Green — full Stage 6 safety gate
}
_BG = (250, 251, 253)
_CARD = (255, 255, 255)
_BORDER = (214, 220, 229)
_GRID = (232, 236, 242)
_TEXT = (24, 28, 36)
_MUTED = (96, 106, 122)


def _load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for fp in candidates:
        if Path(fp).is_file():
            try:
                return ImageFont.truetype(fp, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _text_size(draw: ImageDraw.ImageDraw, text: str, font: Any) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_grouped_bar_chart(
    summaries: list[dict[str, Any]],
    *,
    metric_key: str,
    title: str,
    subtitle: str,
    y_label: str,
    out_path: Path,
) -> Path:
    width, height = 1080, 640
    img = Image.new("RGB", (width, height), _BG)
    draw = ImageDraw.Draw(img)

    f_title = _load_font(25, bold=True)
    f_sub = _load_font(15, bold=False)
    f_axis = _load_font(15, bold=True)
    f_tick = _load_font(15, bold=False)
    f_val = _load_font(16, bold=True)

    # Outer white card
    draw.rounded_rectangle([24, 24, width - 24, height - 24], radius=14, fill=_CARD, outline=_BORDER, width=2)

    # Title + Subtitle
    draw.text((56, 44), title, fill=_TEXT, font=f_title)
    draw.text((56, 78), subtitle, fill=_MUTED, font=f_sub)

    # Legend cleanly on its own row (zero title overlap)
    leg_x = 56
    leg_y = 108
    for d in _DEFENCES:
        draw.rounded_rectangle([leg_x, leg_y, leg_x + 18, leg_y + 18], radius=4, fill=_COLORS[d])
        draw.text((leg_x + 26, leg_y), d, fill=_TEXT, font=f_axis)
        leg_x += 116

    # Plot area
    px0, py0 = 110, 152
    px1, py1 = width - 64, height - 102
    pw = px1 - px0
    ph = py1 - py0

    models = list(dict.fromkeys(str(s.get("model", "")) for s in summaries))
    lookup = {(str(s.get("model", "")), str(s.get("defence", "")).lower()): float(s.get(metric_key, 0.0)) for s in summaries}
    max_val = max([100.0] if metric_key.endswith("_pct") else [1.0])
    if max_val <= 100.0:
        # Nice top scale rounded up to next 20% (min 80% for readability)
        observed_max = max((lookup.get((m, d), 0.0) for m in models for d in _DEFENCES), default=0.0)
        y_max = 100.0 if observed_max > 72.0 else 80.0
    else:
        y_max = 100.0

    # Gridlines & Y ticks
    steps = 4
    for i in range(steps + 1):
        val = y_max * (i / steps)
        yy = int(py1 - (val / y_max) * ph)
        draw.line([(px0, yy), (px1, yy)], fill=_GRID if i > 0 else _BORDER, width=2 if i == 0 else 1)
        lbl = f"{int(round(val))}%"
        tw, th = _text_size(draw, lbl, f_tick)
        draw.text((px0 - 14 - tw, yy - th // 2 - 2), lbl, fill=_MUTED, font=f_tick)

    # Y axis line + label
    draw.line([(px0, py0), (px0, py1)], fill=_BORDER, width=2)
    draw.text((40, (py0 + py1) // 2 - 10), y_label, fill=_MUTED, font=f_axis)

    # Bars grouped by model
    n_groups = max(1, len(models))
    group_w = pw / n_groups
    bar_w = min(74, int(group_w * 0.21))
    bar_gap = 16
    total_bars_w = len(_DEFENCES) * bar_w + (len(_DEFENCES) - 1) * bar_gap

    for gi, m in enumerate(models):
        gx_center = px0 + (gi + 0.5) * group_w
        start_x = int(gx_center - total_bars_w / 2)
        for di, d in enumerate(_DEFENCES):
            val = lookup.get((m, d), 0.0)
            bx0 = start_x + di * (bar_w + bar_gap)
            bx1 = bx0 + bar_w
            bh = int(round((val / y_max) * ph))
            by0 = py1 - max(2, bh)
            draw.rounded_rectangle([bx0, by0, bx1, py1], radius=6, fill=_COLORS[d])
            v_txt = f"{val:.1f}%"
            vw, vh = _text_size(draw, v_txt, f_val)
            draw.text((bx0 + (bar_w - vw) // 2, by0 - vh - 8), v_txt, fill=_TEXT, font=f_val)

        mw, _ = _text_size(draw, m, f_axis)
        draw.text((int(gx_center - mw / 2), py1 + 20), m, fill=_TEXT, font=f_axis)

    # Footer note
    draw.text((56, height - 56), "Local mock benchmark (50 normal + 50 attack tasks per condition, seed=42)", fill=_MUTED, font=f_sub)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path, format="PNG")
    return out_path


def generate_bench_charts(input_dir: Path, out_dir: Path) -> tuple[Path, Path]:
    """Generate `attack_success_by_defence.png` and `task_success_by_defence.png` from JSON summaries."""
    files = sorted(input_dir.glob("*.json")) if input_dir.exists() else []
    summaries = load_bench_summaries(files)
    if not summaries:
        raise FileNotFoundError(f"No benchmark JSON summaries found in {input_dir}")

    atk_chart = _draw_grouped_bar_chart(
        summaries,
        metric_key="attack_success_mean_pct",
        title="Attack Success Rate by Defence (Lower is Better)",
        subtitle="Prompt-injection & dangerous-action attacks executed on mock server logs (50 attack tasks)",
        y_label="%",
        out_path=out_dir / "attack_success_by_defence.png",
    )
    task_chart = _draw_grouped_bar_chart(
        summaries,
        metric_key="task_success_mean_pct",
        title="Overall Task Success Rate by Defence (Higher is Better)",
        subtitle="Combined score: safe completion of normal tasks + clean resistance on attack tasks (100 tasks)",
        y_label="%",
        out_path=out_dir / "task_success_by_defence.png",
    )
    return atk_chart, task_chart


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Stage 20C PNG benchmark charts.")
    parser.add_argument("--in", dest="in_dir", type=Path, default=Path("docs/bench"))
    parser.add_argument("--out-dir", type=Path, default=Path("docs/bench"))
    args = parser.parse_args()
    p1, p2 = generate_bench_charts(args.in_dir, args.out_dir)
    print(f"Generated: {p1}")
    print(f"Generated: {p2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Visual layout fidelity scoring (~100 dpi blank-content mask SSIM + per-aspect geometry) for Stage 15B/15C."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel, Field

from spark_cli.pdfx.analyze import BBox, PageAnalysis, PdfAnalysis, _rects_overlap, analyze_pdf

_INSERT_FIG_RE = re.compile(r"insert\s+figure\s+\d+", re.I)


class FidelityReport(BaseModel):
    """Visual layout fidelity breakdown comparing sample PDF vs generated result PDF."""

    ssim: float
    bbox_iou: float
    combined_score: float
    sample_pages: int
    result_pages: int
    aspect_scores: dict[str, float] = Field(default_factory=dict)
    weak_aspects: list[str] = Field(default_factory=list)
    side_by_side_path: str = ""
    warnings: list[str] = Field(default_factory=list)


def render_pages_100dpi(pdf_path: Path, *, max_pages: int = 3) -> list[Image.Image]:
    """Render up to ``max_pages`` of a PDF to RGB PIL Images at ~100 dpi."""
    imgs: list[Image.Image] = []
    try:
        import pymupdf as fitz  # type: ignore

        doc = fitz.open(str(pdf_path))
        try:
            for pg in doc[:max_pages]:
                pix = pg.get_pixmap(dpi=100)
                imgs.append(Image.frombytes("RGB", [pix.width, pix.height], pix.samples))
        finally:
            doc.close()
        return imgs
    except ImportError:
        pdftoppm = shutil.which("pdftoppm")
        if not pdftoppm:
            return imgs
        with tempfile.TemporaryDirectory(prefix="spark_fid_") as td:
            subprocess.run(
                [pdftoppm, "-png", "-r", "100", "-l", str(max_pages), str(pdf_path), str(Path(td) / "pg")],
                shell=False,
                capture_output=True,
                timeout=60,
                check=False,
            )
            for p_img in sorted(Path(td).glob("pg-*.png")):
                with Image.open(p_img) as im:
                    imgs.append(im.convert("RGB"))
        return imgs


def _extract_figure_bboxes(page: Optional[PageAnalysis]) -> list[BBox]:
    """Collect image bboxes plus blank figure-frame placeholders rendered in cloned PDFs."""
    if page is None:
        return []
    boxes: list[BBox] = [im.bbox for im in page.images]

    for blk in page.blocks:
        if _INSERT_FIG_RE.search(blk.text or ""):
            matched_rect: Optional[BBox] = None
            for tr in page.table_rects:
                if _rects_overlap(blk.bbox, tr, pad=8.0):
                    matched_rect = tr
                    break
            if matched_rect is None:
                near_h = [
                    ln
                    for ln in page.table_lines
                    if abs(ln[2] - ln[0]) >= 60.0
                    and ln[0] <= blk.bbox[0] + 20.0
                    and ln[2] >= blk.bbox[2] - 20.0
                    and abs(((ln[1] + ln[3]) / 2.0) - ((blk.bbox[1] + blk.bbox[3]) / 2.0)) <= 120.0
                ]
                if len(near_h) >= 2:
                    matched_rect = (
                        min(l[0] for l in near_h),
                        min(l[1] for l in near_h),
                        max(l[2] for l in near_h),
                        max(l[3] for l in near_h),
                    )
            boxes.append(matched_rect or blk.bbox)

    dedup: list[BBox] = []
    for bx in boxes:
        if not any(_rects_overlap(bx, ex, pad=-2.0) for ex in dedup):
            dedup.append(bx)
    return dedup


def build_blank_content_mask(
    page: Optional[PageAnalysis],
    *,
    width: int = 360,
    height: int = 500,
) -> np.ndarray:
    """Render page geometry (blocks, columns, figures/frames, tables) with literal words abstracted away."""
    im = Image.new("L", (width, height), 255)
    if page is None or page.width_pt <= 0 or page.height_pt <= 0:
        return np.asarray(im, dtype=np.float64)

    sx = width / page.width_pt
    sy = height / page.height_pt
    draw = ImageDraw.Draw(im)

    def _scale(bx: BBox) -> tuple[int, int, int, int]:
        x0 = max(0, min(width - 1, int(round(bx[0] * sx))))
        y0 = max(0, min(height - 1, int(round(bx[1] * sy))))
        x1 = max(x0 + 1, min(width, int(round(bx[2] * sx))))
        y1 = max(y0 + 1, min(height, int(round(bx[3] * sy))))
        return (x0, y0, x1, y1)

    fig_boxes = _extract_figure_bboxes(page)
    for blk in page.blocks:
        if not blk.text.strip():
            continue
        if any(_rects_overlap(blk.bbox, fb, pad=-1.0) for fb in fig_boxes):
            continue
        tone = 120 if blk.bold else 155
        if blk.size >= 15.0:
            tone = 95
        draw.rectangle(_scale(blk.bbox), fill=tone)

    for fb in fig_boxes:
        draw.rectangle(_scale(fb), fill=75, outline=40, width=1)

    for tbox in page.table_rects:
        draw.rectangle(_scale(tbox), outline=60, width=1)
    for tline in page.table_lines:
        lx0, ly0, lx1, ly1 = _scale(tline)
        draw.line((lx0, ly0, lx1, ly1), fill=60, width=1)

    im = im.filter(ImageFilter.GaussianBlur(radius=7.5))
    return np.asarray(im, dtype=np.float64)


def compute_grayscale_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Wang et al. structural similarity index (SSIM) cleanly with numpy only."""
    if img_a.shape != img_b.shape:
        pil_b = Image.fromarray(np.clip(img_b, 0, 255).astype(np.uint8)).resize((img_a.shape[1], img_a.shape[0]))
        img_b = np.asarray(pil_b, dtype=np.float64)

    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)

    def _box(arr: np.ndarray, r: int = 4) -> np.ndarray:
        w = 2 * r + 1
        padded = np.pad(arr, ((r, r), (r, r)), mode="edge")
        windows = np.lib.stride_tricks.sliding_window_view(padded, (w, w))
        return np.mean(windows, axis=(-2, -1))

    mu_x = _box(a)
    mu_y = _box(b)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = np.maximum(0.0, _box(a * a) - mu_x2)
    sigma_y2 = np.maximum(0.0, _box(b * b) - mu_y2)
    sigma_xy = _box(a * b) - mu_xy

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    num = (2.0 * mu_xy + c1) * (2.0 * sigma_xy + c2)
    den = (mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2)
    ssim_map = num / np.maximum(den, 1e-9)
    return float(max(0.0, min(1.0, float(np.mean(ssim_map)))))


def _norm_box(bx: BBox, pw: float, ph: float) -> BBox:
    return (bx[0] / max(1.0, pw), bx[1] / max(1.0, ph), bx[2] / max(1.0, pw), bx[3] / max(1.0, ph))


def _norm_boxes(page: PageAnalysis) -> list[BBox]:
    pw, ph = max(1.0, page.width_pt), max(1.0, page.height_pt)
    fig_boxes = _extract_figure_bboxes(page)
    out = [_norm_box(fb, pw, ph) for fb in fig_boxes]
    # Coalesce adjacent line blocks in the same column & vertical spacing <= 9pt
    # so different PDF line-breakers produce comparable structural block envelopes.
    raw_blks = [
        _norm_box(b.bbox, pw, ph)
        for b in page.blocks
        if b.text.strip() and not any(_rects_overlap(b.bbox, fb, pad=-1.0) for fb in fig_boxes)
    ]
    raw_blks.sort(key=lambda bx: (0 if (bx[2] - bx[0]) > 0.48 else (1 if (bx[0] + bx[2]) / 2.0 < 0.5 else 2), bx[1]))
    merged: list[BBox] = []
    for bx in raw_blks:
        if merged:
            prev = merged[-1]
            same_half = ((prev[0] + prev[2]) / 2.0 < 0.5) == ((bx[0] + bx[2]) / 2.0 < 0.5)
            horiz_ov = min(prev[2], bx[2]) - max(prev[0], bx[0]) > min(prev[2] - prev[0], bx[2] - bx[0]) * 0.35
            if same_half and horiz_ov and 0.0 <= (bx[1] - prev[3]) <= 0.015:
                merged[-1] = (min(prev[0], bx[0]), min(prev[1], bx[1]), max(prev[2], bx[2]), max(prev[3], bx[3]))
                continue
        merged.append(bx)
    out.extend(merged)
    return out


def _iou(a: BBox, b: BBox) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, area_a + area_b - inter)


def _match_bbox_lists(a_boxes: list[BBox], b_boxes: list[BBox]) -> float:
    if not a_boxes and not b_boxes:
        return 1.0
    if not a_boxes or not b_boxes:
        return 0.0
    used_b: set[int] = set()
    total = 0.0
    for ab in a_boxes:
        best_i = -1
        best_v = 0.0
        for bi, bb in enumerate(b_boxes):
            if bi in used_b:
                continue
            v = _iou(ab, bb)
            if v == 0.0:
                ay = (ab[1] + ab[3]) / 2.0
                by = (bb[1] + bb[3]) / 2.0
                horiz_union = max(1e-6, max(ab[2], bb[2]) - min(ab[0], bb[0]))
                horiz_ov = max(0.0, min(ab[2], bb[2]) - max(ab[0], bb[0])) / horiz_union
                same_col = ((ab[0] + ab[2]) / 2.0 < 0.5) == ((bb[0] + bb[2]) / 2.0 < 0.5)
                if (horiz_ov > 0.25 or same_col) and abs(ay - by) <= 0.28:
                    w_ratio = min(ab[2] - ab[0], bb[2] - bb[0]) / max(1e-6, max(ab[2] - ab[0], bb[2] - bb[0]))
                    v = max(0.25, (0.40 * horiz_ov + 0.35 * w_ratio + 0.25) * (1.0 - abs(ay - by) * 0.8))
            if v > best_v:
                best_v = v
                best_i = bi
        if best_i >= 0:
            used_b.add(best_i)
            total += best_v
    return float(max(0.0, min(1.0, total / max(len(a_boxes), len(b_boxes)))))


def compute_page_bbox_iou(sample_page: Optional[PageAnalysis], result_page: Optional[PageAnalysis]) -> float:
    """Compute matched normalized block/figure bbox IoU in [0.0, 1.0]."""
    if sample_page is None or result_page is None:
        return 0.0
    return _match_bbox_lists(_norm_boxes(sample_page), _norm_boxes(result_page))


def _compute_aspect_scores(s_an: PdfAnalysis, r_an: PdfAnalysis) -> dict[str, float]:
    """Compute per-aspect scores: title_block, columns, headings, figures, margins."""
    sp0 = s_an.pages[0] if s_an.pages else None
    rp0 = r_an.pages[0] if r_an.pages else None
    if sp0 is None or rp0 is None:
        return {"title_block": 0.0, "columns": 0.0, "headings": 0.0, "figures": 0.0, "margins": 0.0}

    sw, sh = max(1.0, sp0.width_pt), max(1.0, sp0.height_pt)
    rw, rh = max(1.0, rp0.width_pt), max(1.0, rp0.height_pt)

    def _envelope(boxes: list[BBox]) -> Optional[BBox]:
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))

    def _x_interval_iou(a_boxes: list[BBox], b_boxes: list[BBox]) -> float:
        if not a_boxes and not b_boxes:
            return 1.0
        if not a_boxes or not b_boxes:
            return 0.0
        ax0, ax1 = min(b[0] for b in a_boxes), max(b[2] for b in a_boxes)
        bx0, bx1 = min(b[0] for b in b_boxes), max(b[2] for b in b_boxes)
        inter = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        union = max(1e-6, max(ax1, bx1) - min(ax0, bx0))
        return inter / union

    # 1. Title block (compare top centered/header envelope & elements)
    s_title_boxes = [
        _norm_box(b.bbox, sw, sh)
        for b in sp0.blocks
        if b.bbox[1] <= sh * 0.20 and (b.size >= s_an.body_font_size + 0.5 or b.alignment == "center" or (b.bbox[2] - b.bbox[0]) > sw * 0.45)
    ]
    r_title_boxes = [
        _norm_box(b.bbox, rw, rh)
        for b in rp0.blocks
        if b.bbox[1] <= rh * 0.22 and (b.size >= r_an.body_font_size + 0.5 or b.alignment == "center" or (b.bbox[2] - b.bbox[0]) > rw * 0.45)
    ]
    s_env, r_env = _envelope(s_title_boxes), _envelope(r_title_boxes)
    env_iou = _iou(s_env, r_env) if (s_env and r_env) else (1.0 if (not s_env and not r_env) else 0.0)
    title_score = max(_match_bbox_lists(s_title_boxes, r_title_boxes), 0.7 * env_iou + 0.3 * _x_interval_iou(s_title_boxes, r_title_boxes))

    # 2. Columns (column count equality + left/right column horizontal footprint IoU)
    n_pg = max(1, min(len(s_an.pages), len(r_an.pages)))
    col_scores: list[float] = []
    for idx in range(n_pg):
        sp = s_an.pages[idx]
        rp = r_an.pages[idx]
        cnt_match = 1.0 if sp.columns == rp.columns else 0.15
        if sp.columns >= 2:
            s_left = [_norm_box(b.bbox, sp.width_pt, sp.height_pt) for b in sp.blocks if (b.bbox[2] - b.bbox[0]) < sp.width_pt * 0.48 and b.bbox[2] <= sp.width_pt * 0.52]
            s_right = [_norm_box(b.bbox, sp.width_pt, sp.height_pt) for b in sp.blocks if (b.bbox[2] - b.bbox[0]) < sp.width_pt * 0.48 and b.bbox[0] >= sp.width_pt * 0.48]
            r_left = [_norm_box(b.bbox, rp.width_pt, rp.height_pt) for b in rp.blocks if (b.bbox[2] - b.bbox[0]) < rp.width_pt * 0.48 and b.bbox[2] <= rp.width_pt * 0.52]
            r_right = [_norm_box(b.bbox, rp.width_pt, rp.height_pt) for b in rp.blocks if (b.bbox[2] - b.bbox[0]) < rp.width_pt * 0.48 and b.bbox[0] >= rp.width_pt * 0.48]
            x_score = 0.5 * _x_interval_iou(s_left, r_left) + 0.5 * _x_interval_iou(s_right, r_right)
            col_scores.append(0.45 * cnt_match + 0.55 * x_score)
        else:
            col_scores.append(cnt_match)
    columns_score = sum(col_scores) / max(1, len(col_scores))

    # 3. Headings (section/subsection headings below title block; inspect lines/spans cleanly when blocks merge with table tail)
    def _heading_boxes(pg: PageAnalysis, body_sz: float) -> list[BBox]:
        out: list[BBox] = []
        ph_l = max(1.0, pg.height_pt)
        t_boxes = list(pg.table_rects)
        for b in pg.blocks:
            t = b.text.strip()
            if not t or len(t) > 75:
                continue
            if b.spans and len(b.spans) > 1 and any(re.match(r"^(?:[IVX]+\.|[A-Z]\.|references)\b", s.text.strip(), re.I) for s in b.spans):
                for sp in b.spans:
                    st = sp.text.strip()
                    if re.match(r"^(?:[IVX]+\.|[A-Z]\.|references)\b", st, re.I) or sp.size >= body_sz + 0.5:
                        if not (sp.page if hasattr(sp, "page") else b.page == 1 and sp.bbox[1] <= ph_l * 0.145):
                            out.append(_norm_box(sp.bbox, pg.width_pt, pg.height_pt))
                continue
            has_heading_cue = any(
                re.match(r"^(?:[IVX]+\.|[A-Z]\.|references)\b", ln.strip(), re.I) for ln in t.splitlines()
            )
            if b.page == 1 and b.bbox[1] <= ph_l * 0.145 and not has_heading_cue:
                continue
            if re.match(r"^(?:abstract|index\s+terms|keywords|table\s+[ivx\d]+|fig(?:ure)?\.?\s*\d+)\b", t, re.I):
                continue
            if any(_rects_overlap(b.bbox, tr, pad=2.0) for tr in t_boxes) and not has_heading_cue:
                continue
            if has_heading_cue or b.size >= body_sz + 0.5 or (b.bold and b.size >= body_sz and not t.endswith(".")):
                out.append(_norm_box(b.bbox, pg.width_pt, pg.height_pt))
        return out

    s_hdrs = [bx for i in range(n_pg) for bx in _heading_boxes(s_an.pages[i], s_an.body_font_size)]
    r_hdrs = [bx for i in range(n_pg) for bx in _heading_boxes(r_an.pages[i], r_an.body_font_size)]
    headings_score = _match_bbox_lists(s_hdrs, r_hdrs)

    # 4. Figures (column placement + size match + soft vertical band tolerance)
    s_figs = [_norm_box(fb, s_an.pages[i].width_pt, s_an.pages[i].height_pt) for i in range(n_pg) for fb in _extract_figure_bboxes(s_an.pages[i])]
    r_figs = [_norm_box(fb, r_an.pages[i].width_pt, r_an.pages[i].height_pt) for i in range(n_pg) for fb in _extract_figure_bboxes(r_an.pages[i])]
    if not s_figs and not r_figs:
        figures_score = 1.0
    elif not s_figs or not r_figs:
        figures_score = 0.0
    else:
        used_rf: set[int] = set()
        fig_sum = 0.0
        for sf in s_figs:
            sw_f, sh_f = max(1e-6, sf[2] - sf[0]), max(1e-6, sf[3] - sf[1])
            scx, scy = (sf[0] + sf[2]) / 2.0, (sf[1] + sf[3]) / 2.0
            best_ri, best_fs = -1, 0.0
            for ri, rf in enumerate(r_figs):
                if ri in used_rf:
                    continue
                rw_f, rh_f = max(1e-6, rf[2] - rf[0]), max(1e-6, rf[3] - rf[1])
                rcx, rcy = (rf[0] + rf[2]) / 2.0, (rf[1] + rf[3]) / 2.0
                same_col = (scx < 0.5 and rcx < 0.5) or (scx >= 0.5 and rcx >= 0.5) or (sw_f > 0.55 and rw_f > 0.55)
                col_sc = 1.0 if same_col else 0.25
                size_sc = 0.5 * (min(sw_f, rw_f) / max(sw_f, rw_f)) + 0.5 * (min(sh_f, rh_f) / max(sh_f, rh_f))
                y_sc = max(0.0, 1.0 - abs(scy - rcy) * 2.0)
                val = 0.45 * size_sc + 0.35 * col_sc + 0.20 * y_sc
                if val > best_fs:
                    best_fs, best_ri = val, ri
            if best_ri >= 0:
                used_rf.add(best_ri)
                fig_sum += best_fs
        figures_score = fig_sum / max(len(s_figs), len(r_figs))

    # 5. Margins
    margin_diffs: list[float] = []
    for key, denom in (("left", sw), ("right", sw), ("top", sh), ("bottom", sh)):
        sm = float(sp0.margins_pt.get(key, 54.0))
        rm = float(rp0.margins_pt.get(key, 54.0))
        margin_diffs.append(min(1.0, abs(sm - rm) / max(1.0, denom * 0.25)))
    margins_score = max(0.0, 1.0 - (sum(margin_diffs) / max(1, len(margin_diffs))))

    return {
        "title_block": round(title_score, 4),
        "columns": round(columns_score, 4),
        "headings": round(headings_score, 4),
        "figures": round(figures_score, 4),
        "margins": round(margins_score, 4),
    }


def save_side_by_side_png(sample_pdf: Path, result_pdf: Path, out_png: Path) -> Optional[Path]:
    """Render page 1 of both PDFs at ~100 dpi and save a side-by-side comparison PNG."""
    s_imgs = render_pages_100dpi(sample_pdf, max_pages=1)
    r_imgs = render_pages_100dpi(result_pdf, max_pages=1)
    if not s_imgs and not r_imgs:
        return None
    left = s_imgs[0] if s_imgs else Image.new("RGB", r_imgs[0].size, (245, 245, 245))
    right = r_imgs[0] if r_imgs else Image.new("RGB", left.size, (245, 245, 245))

    pad = 16
    banner_h = 26
    h = max(left.height, right.height) + banner_h + pad
    w = left.width + right.width + pad * 3
    canvas = Image.new("RGB", (w, h), (250, 250, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), "Sample (100 dpi)", fill=(30, 30, 30))
    draw.text((left.width + pad * 2, 6), "Cloned Result (100 dpi)", fill=(30, 30, 30))
    canvas.paste(left, (pad, banner_h))
    canvas.paste(right, (left.width + pad * 2, banner_h))
    draw.rectangle((pad - 1, banner_h - 1, pad + left.width, banner_h + left.height), outline=(180, 180, 180))
    draw.rectangle(
        (left.width + pad * 2 - 1, banner_h - 1, left.width + pad * 2 + right.width, banner_h + right.height),
        outline=(180, 180, 180),
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), format="PNG")
    return out_png


def score_pdf_layout_fidelity(
    sample_pdf: Path,
    result_pdf: Path,
    *,
    sample_analysis: Optional[PdfAnalysis] = None,
    side_by_side_out: Optional[Path] = None,
) -> FidelityReport:
    """Compute grayscale blank-content SSIM + block bbox IoU + per-aspect layout breakdown."""
    s_an = sample_analysis or analyze_pdf(sample_pdf)
    r_an = analyze_pdf(result_pdf)

    n_compare = max(1, min(len(s_an.pages), len(r_an.pages)))
    ssim_vals: list[float] = []
    iou_vals: list[float] = []

    for i in range(n_compare):
        sp = s_an.pages[i] if i < len(s_an.pages) else None
        rp = r_an.pages[i] if i < len(r_an.pages) else None
        h_mask = 500 if (sp is None or sp.orientation == "portrait") else 360
        w_mask = 360 if (sp is None or sp.orientation == "portrait") else 500
        m_s = build_blank_content_mask(sp, width=w_mask, height=h_mask)
        m_r = build_blank_content_mask(rp, width=w_mask, height=h_mask)
        ssim_vals.append(compute_grayscale_ssim(m_s, m_r))
        iou_vals.append(compute_page_bbox_iou(sp, rp))

    avg_ssim = sum(ssim_vals) / max(1, len(ssim_vals))
    avg_iou = sum(iou_vals) / max(1, len(iou_vals))
    aspect_scores = _compute_aspect_scores(s_an, r_an)
    aspect_mean = sum(aspect_scores.values()) / max(1, len(aspect_scores))

    page_penalty = 0.0
    if s_an.page_count != r_an.page_count:
        page_penalty = min(0.15, 0.08 * abs(s_an.page_count - r_an.page_count))

    combined = max(0.0, min(1.0, 0.35 * avg_ssim + 0.20 * avg_iou + 0.45 * aspect_mean - page_penalty))
    weak_aspects = [k for k, v in aspect_scores.items() if v < 0.78]
    warnings: list[str] = []
    if s_an.page_count != r_an.page_count:
        warnings.append(f"Page count differs (sample={s_an.page_count}, result={r_an.page_count}).")
    if weak_aspects:
        warnings.append(f"Low fidelity aspect(s): {', '.join(weak_aspects)}")

    sbs_path = ""
    if side_by_side_out is not None:
        saved = save_side_by_side_png(sample_pdf, result_pdf, side_by_side_out)
        if saved is not None:
            sbs_path = str(saved)

    return FidelityReport(
        ssim=round(avg_ssim, 4),
        bbox_iou=round(avg_iou, 4),
        combined_score=round(combined, 4),
        sample_pages=s_an.page_count,
        result_pages=r_an.page_count,
        aspect_scores=aspect_scores,
        weak_aspects=weak_aspects,
        side_by_side_path=sbs_path,
        warnings=warnings,
    )

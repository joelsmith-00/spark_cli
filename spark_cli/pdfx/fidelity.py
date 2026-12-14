"""Visual layout fidelity scoring (~100 dpi blank-content mask SSIM + bbox IoU) for Stage 15B."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from pydantic import BaseModel

from spark_cli.pdfx.analyze import BBox, PageAnalysis, PdfAnalysis, analyze_pdf


class FidelityReport(BaseModel):
    """Visual layout fidelity breakdown comparing sample PDF vs generated result PDF."""

    ssim: float
    bbox_iou: float
    combined_score: float
    sample_pages: int
    result_pages: int
    side_by_side_path: str = ""
    warnings: list[str] = []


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


def build_blank_content_mask(
    page: Optional[PageAnalysis],
    *,
    width: int = 360,
    height: int = 500,
) -> np.ndarray:
    """Render page geometry (block regions, headers/footers, table borders, images) with text masked out.

    Differing user wording at identical layout coordinates yields identical structural blocks so SSIM
    measures layout alignment, scale, columns, tables, and image placement rather than literal strings.
    """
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

    for blk in page.blocks:
        if not blk.text.strip():
            continue
        # Paint structural density bar scaled slightly by font weight/size; words inside are abstracted away
        tone = 120 if blk.bold else 155
        if blk.size >= 15.0:
            tone = 95
        draw.rectangle(_scale(blk.bbox), fill=tone)

    for img_info in page.images:
        draw.rectangle(_scale(img_info.bbox), fill=70, outline=40, width=1)

    for tbox in page.table_rects:
        draw.rectangle(_scale(tbox), outline=60, width=1)
    for tline in page.table_lines:
        lx0, ly0, lx1, ly1 = _scale(tline)
        draw.line((lx0, ly0, lx1, ly1), fill=60, width=1)

    im = im.filter(ImageFilter.GaussianBlur(radius=1.5))
    return np.asarray(im, dtype=np.float64)


def compute_grayscale_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Compute Wang et al. structural similarity index (SSIM) cleanly with numpy only."""
    if img_a.shape != img_b.shape:
        # Resize img_b to match img_a via PIL
        pil_b = Image.fromarray(np.clip(img_b, 0, 255).astype(np.uint8)).resize((img_a.shape[1], img_a.shape[0]))
        img_b = np.asarray(pil_b, dtype=np.float64)

    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)

    # Smooth local window statistics via pure NumPy float64 sliding window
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


def _norm_boxes(page: PageAnalysis) -> list[BBox]:
    pw = max(1.0, page.width_pt)
    ph = max(1.0, page.height_pt)
    out: list[BBox] = []
    for blk in page.blocks:
        if blk.text.strip():
            bx = blk.bbox
            out.append((bx[0] / pw, bx[1] / ph, bx[2] / pw, bx[3] / ph))
    for img in page.images:
        bx = img.bbox
        out.append((bx[0] / pw, bx[1] / ph, bx[2] / pw, bx[3] / ph))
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


def compute_page_bbox_iou(sample_page: Optional[PageAnalysis], result_page: Optional[PageAnalysis]) -> float:
    """Compute matched normalized block/image bbox IoU in [0.0, 1.0]."""
    if sample_page is None or result_page is None:
        return 0.0
    s_boxes = _norm_boxes(sample_page)
    r_boxes = _norm_boxes(result_page)
    if not s_boxes and not r_boxes:
        return 1.0
    if not s_boxes or not r_boxes:
        return 0.0

    # Greedy one-to-one matching prioritizing strongest overlaps + vertical proximity bonus
    used_r: set[int] = set()
    total_iou = 0.0
    for sb in s_boxes:
        best_idx = -1
        best_val = 0.0
        for ri, rb in enumerate(r_boxes):
            if ri in used_r:
                continue
            val = _iou(sb, rb)
            if val > best_val:
                best_val = val
                best_idx = ri
        if best_idx >= 0:
            used_r.add(best_idx)
            total_iou += best_val
    return float(max(0.0, min(1.0, total_iou / max(len(s_boxes), len(r_boxes)))))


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
    draw.rectangle((left.width + pad * 2 - 1, banner_h - 1, left.width + pad * 2 + right.width, banner_h + right.height), outline=(180, 180, 180))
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
    """Compute grayscale blank-content SSIM + block bbox IoU across aligned pages."""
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

    # Mild page-count mismatch penalty
    page_penalty = 0.0
    if s_an.page_count != r_an.page_count:
        page_penalty = min(0.15, 0.08 * abs(s_an.page_count - r_an.page_count))

    combined = max(0.0, min(1.0, 0.55 * avg_ssim + 0.45 * avg_iou - page_penalty))
    warnings: list[str] = []
    if s_an.page_count != r_an.page_count:
        warnings.append(f"Page count differs (sample={s_an.page_count}, result={r_an.page_count}).")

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
        side_by_side_path=sbs_path,
        warnings=warnings,
    )

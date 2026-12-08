"""Tests for Stage 8E-4: fill-template (.pptx local mode, experimental Canva live mock mode, routing, and safety)."""

from __future__ import annotations

import asyncio
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import re
from typing import Any, Optional

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt
import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, get_spark_home, load_config
from spark_cli.main import app
from spark_cli.office.fill_template import (
    CANVA_BLOCKED_GUIDANCE,
    CanvaBlockedError,
    FillTemplateRecipe,
    apply_mapped_pptx,
    assert_canva_safe_action,
    inspect_pptx_template,
    load_fill_content,
    map_content_to_slides,
    run_canva_live_fill,
)
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.registry import extract_recipe_inputs, match_recipe
from spark_cli.safety.paths import add_allowed_root

cli_runner = CliRunner()


class FakeFillTemplateProvider(BaseProvider):
    """Deterministic fake provider returning strictly grounded JSON slide mappings."""

    def __init__(self, *, slides_override: Optional[list[dict[str, Any]]] = None) -> None:
        self._override = slides_override

    @property
    def name(self) -> str:
        return "fake-fill-template"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return "OK"

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> str:
        if self._override is not None:
            return json.dumps({"slides": self._override})
        # Extract real box_ids dynamically from prompt payload so tests remain exact
        prompt = str(messages[-1].get("content", ""))
        ids = re.findall(r'"box_id":\s*"([^"]+)"', prompt)
        s1_boxes = [bid for bid in ids if bid.startswith("s1_")]
        s2_boxes = [bid for bid in ids if bid.startswith("s2_")]

        slides_out: list[dict[str, Any]] = []
        if s1_boxes:
            target_narrow = s1_boxes[-1]
            slides_out.append(
                {
                    "source_slide": 1,
                    "boxes": [
                        {"box_id": s1_boxes[0], "text": "Quarterly Architecture Update"},
                        *(
                            [
                                {
                                    "box_id": target_narrow,
                                    "text": (
                                        "Extremely verbose paragraph repeated to test deterministic "
                                        "geometric character shortening when box width is narrow: "
                                        + ("local systems engineering metrics " * 8)
                                    ),
                                }
                            ]
                            if len(s1_boxes) > 1
                            else []
                        ),
                    ],
                    "notes": "Focus on deterministic local execution.",
                }
            )
            # Duplicated layout slide for extra user section
            slides_out.append(
                {
                    "source_slide": 1,
                    "boxes": [
                        {"box_id": s1_boxes[0], "text": "Rollout Milestones"},
                        *(
                            [{"box_id": target_narrow, "text": "Phase 1 validation complete in Q4."}]
                            if len(s1_boxes) > 1
                            else []
                        ),
                    ],
                }
            )
        elif s2_boxes:
            slides_out.append(
                {
                    "source_slide": 2,
                    "boxes": [{"box_id": s2_boxes[0], "text": "Single slide summary"}],
                }
            )
        return json.dumps({"slides": slides_out})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    with LocalTestServer() as srv:
        yield srv


def _setup_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    work = tmp_path / "presentations"
    work.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(work))
    dl = tmp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(dl))
    return work


def _make_fake_template_pptx(path: Path) -> Path:
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # Slide 1: Title + narrow styled textbox + embedded image (flattened text simulation)
    s1 = prs.slides.add_slide(prs.slide_layouts[1])
    title_ph = s1.shapes.title
    title_ph.text = "SAMPLE_TITLE_DO_NOT_COPY"
    for r in title_ph.text_frame.paragraphs[0].runs:
        r.font.name = "Calibri"
        r.font.size = Pt(34)
        r.font.color.rgb = RGBColor(18, 52, 86)

    # Narrow small textbox to force geometric max_chars limit
    tb = s1.shapes.add_textbox(Inches(0.8), Inches(2.0), Inches(2.5), Inches(0.8))
    tf = tb.text_frame
    p = tf.paragraphs[0]
    p.text = "SAMPLE_BODY_DO_NOT_COPY"
    for r in p.runs:
        r.font.name = "MissingCustomFont999"
        r.font.size = Pt(18)
        r.font.color.rgb = RGBColor(40, 80, 120)

    # Embed a small PNG image shape
    img_buf = BytesIO()
    Image.new("RGB", (64, 64), color=(20, 90, 160)).save(img_buf, format="PNG")
    img_buf.seek(0)
    s1.shapes.add_picture(img_buf, Inches(6.0), Inches(2.0), Inches(2.0), Inches(2.0))
    s1.notes_slide.notes_text_frame.text = "Template sample speaker note"

    # Slide 2: Spare slide left unused by content (to verify deletion prompt / clearing)
    s2 = prs.slides.add_slide(prs.slide_layouts[0])
    s2.shapes.title.text = "SPARE_SAMPLE_SLIDE_DO_NOT_COPY"

    # Slide 3: Another layout to ensure clearing unused sample content
    s3 = prs.slides.add_slide(prs.slide_layouts[5])
    s3.shapes.title.text = "UNUSED_TEMPLATE_TITLE"

    prs.save(str(path))
    return path


def test_pptx_inspect_mapping_overflow_duplication_and_routing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Test .pptx inspection, geometric overflow shortening, layout duplication, font preservation, sample clearing, and routing."""
    work = _setup_env(tmp_path, monkeypatch)
    tpl_path = _make_fake_template_pptx(work / "template.pptx")
    orig_sha = hashlib.sha256(tpl_path.read_bytes()).hexdigest()

    notes_file = work / "notes.txt"
    notes_file.write_text(
        "Quarterly Architecture Update\nPhase 1 validation complete in Q4.\n",
        encoding="utf-8",
    )

    structure = inspect_pptx_template(tpl_path)
    assert len(structure.slides) == 3
    assert structure.slides[0].pictures_count == 1
    assert any(not b.fillable and b.kind == "image" for b in structure.slides[0].boxes)
    assert structure.unfillable_warnings

    provider = FakeFillTemplateProvider()
    user_text, _ = load_fill_content(notes_file)
    mapped = map_content_to_slides(structure, user_text, provider)
    assert len(mapped["slides"]) == 2
    assert mapped["slides"][1]["is_duplicate_layout"] is True
    assert any("shortened" in w.lower() for w in mapped["warnings"])
    assert 2 in mapped["unused_source_slides"]

    # Every box text must strictly obey its box max_chars
    boxes_s1 = {b.box_id: b for b in structure.slides[0].boxes if b.fillable}
    for bid, txt in mapped["slides"][0]["boxes"].items():
        assert len(txt) <= boxes_s1[bid].max_chars

    # Write filled .pptx deleting unused slides 2 and 3
    out_kept = work / "out_kept.pptx"
    apply_mapped_pptx(structure, mapped, out_kept, delete_unused_slides=True)

    # Original file is completely untouched
    assert hashlib.sha256(tpl_path.read_bytes()).hexdigest() == orig_sha

    filled_prs = Presentation(str(out_kept))
    # Initial had 3 slides; slides 2 & 3 unused deleted; slide 1 duplicated once -> 2 output slides
    assert len(filled_prs.slides) == 2

    all_texts = []
    for sl in filled_prs.slides:
        for sh in sl.shapes:
            if getattr(sh, "has_text_frame", False):
                all_texts.append(sh.text_frame.text)
    combined = "\n".join(all_texts)
    assert "Quarterly Architecture Update" in combined
    assert "Rollout Milestones" in combined
    assert "SAMPLE_TITLE_DO_NOT_COPY" not in combined
    assert "SAMPLE_BODY_DO_NOT_COPY" not in combined
    assert "SPARE_SAMPLE_SLIDE_DO_NOT_COPY" not in combined

    # Style preserved on filled slide 1 title
    first_title_run = filled_prs.slides[0].shapes.title.text_frame.paragraphs[0].runs[0]
    assert first_title_run.font.name == "Calibri"
    assert first_title_run.font.color.rgb == RGBColor(18, 52, 86)

    # Interactive recipe approval rejection & CLI end-to-end --yes
    recipe = FillTemplateRecipe()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    with pytest.raises(ValueError, match="cancelled"):
        asyncio.run(
            recipe.generate(
                {
                    "template": str(tpl_path),
                    "content": str(notes_file),
                    "mode": "pptx",
                    "yes": False,
                    "_console": con,
                    "_input_fn": lambda _p: "n",
                },
                provider,
            )
        )

    # Routing check + default Canva URL guidance -> mode pptx
    matched, score = match_recipe("fill this canva template with my content")
    assert matched is not None and matched.name == "fill-template"
    assert score >= 0.8

    extracted_canva_default = asyncio.run(
        extract_recipe_inputs(
            matched,
            "fill this canva template https://example.invalid/design/MOCKID/edit with my notes",
            None,
            provider,
        )
    )
    assert extracted_canva_default["mode"] == "pptx"
    with pytest.raises(ValueError, match="Export the template as PPTX from Canva first"):
        asyncio.run(recipe.generate({**extracted_canva_default, "_console": con}, provider))

    # Action guards for Canva
    for bad_action in ("Publish to web", "Share link", "Order prints", "Upgrade to Pro", "Buy asset"):
        with pytest.raises(PermissionError, match="BLOCKED"):
            assert_canva_safe_action(bad_action)

    # CLI guarded --test checks
    monkeypatch.delenv("SPARK_LIVE_TEST", raising=False)
    r_guard = cli_runner.invoke(app, ["fill-template", "--test", "--mode", "canva-live"])
    assert r_guard.exit_code == 1
    assert "SPARK_LIVE_TEST=1" in re.sub(r"\x1b\[[0-9;]*m", "", r_guard.output)

    monkeypatch.setenv("SPARK_LIVE_TEST", "1")
    monkeypatch.delenv("SPARK_TEST_CANVA_URL", raising=False)
    r_no_url = cli_runner.invoke(app, ["fill-template", "--test", "--mode", "canva-live"])
    assert r_no_url.exit_code == 1
    assert "SPARK_TEST_CANVA_URL" in re.sub(r"\x1b\[[0-9;]*m", "", r_no_url.output)


def test_canva_live_mock_copy_edit_verify_payment_premium_and_download(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise Canva live mode against LocalTestServer: copy-before-edit, nocopy STOP, read-back verify, premium skip, payment stop, and PPTX download."""
    _setup_env(tmp_path, monkeypatch)
    test_server.reset_mock_form()
    cfg = load_config()
    base = test_server.base_url
    provider = FakeFillTemplateProvider()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    delays: list[float] = []

    async def fake_sleep(d: float) -> None:
        delays.append(d)

    async def _run_cases() -> dict[str, Any]:
        async with BrowserSession(headless=True, downloads_dir=cfg.downloads_dir, config=cfg) as sess:
            # 1. /edit link MUST copy before editing; original ORIG100 never edited
            res_ok = await run_canva_live_fill(
                f"{base}/canva-mock/design/ORIG100/edit?mode=normal",
                "Page One Title\nFirst body summary\n\nPage Two Title\nSecond body summary\n\nPage Three Title\nDuplicated page content",
                session=sess,
                provider=provider,
                download_fmt="pptx",
                headless=True,
                pause_range=(1.0, 2.0),
                console=con,
                sleep_fn=fake_sleep,
            )

            # 2. mode=nocopy MUST STOP and refuse editing original
            nocopy_err = ""
            try:
                await run_canva_live_fill(
                    f"{base}/canva-mock/design/ORIG200/edit?mode=nocopy",
                    "Should fail",
                    session=sess,
                    provider=provider,
                    headless=True,
                    pause_range=(0.0, 0.0),
                    console=con,
                    sleep_fn=fake_sleep,
                )
            except Exception as err:
                nocopy_err = str(err)

            # 3. mode=payment MUST stop cleanly at payment dialog
            payment_err = ""
            try:
                await run_canva_live_fill(
                    f"{base}/canva-mock/design/ORIG300/edit?mode=payment",
                    "Should stop at payment",
                    session=sess,
                    provider=provider,
                    headless=True,
                    pause_range=(0.0, 0.0),
                    console=con,
                    sleep_fn=fake_sleep,
                )
            except Exception as err:
                payment_err = str(err)

            # 4. mode=premium on page 1 + noedit on page 2 -> partial / needs manual edit
            res_prem = await run_canva_live_fill(
                f"{base}/canva-mock/design/ORIG400/edit?mode=premium",
                "Title Ok\nBody Premium\n\nSlide Two Text",
                session=sess,
                provider=provider,
                headless=True,
                pause_range=(0.0, 0.0),
                console=con,
                sleep_fn=fake_sleep,
            )

            res_noedit = await run_canva_live_fill(
                f"{base}/canva-mock/design/ORIG500/edit?mode=noedit",
                "Page One\nBody\n\nPage Two Uneditable",
                session=sess,
                provider=provider,
                headless=True,
                pause_range=(0.0, 0.0),
                console=con,
                sleep_fn=fake_sleep,
            )

            return {
                "res_ok": res_ok,
                "nocopy_err": nocopy_err,
                "payment_err": payment_err,
                "res_prem": res_prem,
                "res_noedit": res_noedit,
            }

    out = asyncio.run(_run_cases())

    # 1. Verify copy created & original NEVER edited + 3 pages filled (with Duplicate page) + PPTX downloaded & verified
    res_ok = out["res_ok"]
    assert res_ok["copy_design_id"] == "ORIG100_COPY"
    assert res_ok["original_design_id"] == "ORIG100"
    assert len(res_ok["pages"]) == 3
    assert all(p["status"] == "filled" for p in res_ok["pages"])
    assert res_ok["downloaded_pptx"] is not None
    assert Path(res_ok["downloaded_pptx"]).exists()
    assert any(1.0 <= d <= 2.0 for d in delays)

    edits = test_server._server._mock_canva_edits
    assert edits
    assert all(e["design_id"].endswith("_COPY") for e in edits)
    assert not any(e["design_id"] in ("ORIG100", "ORIG200", "ORIG300", "ORIG400", "ORIG500") for e in edits)
    assert test_server._server._mock_canva_forbidden == []

    # 2. nocopy stopped cleanly
    assert "Make a copy" in out["nocopy_err"] or "original" in out["nocopy_err"].lower()

    # 3. payment stopped cleanly with debug screenshot in ~/.spark/debug
    assert "payment" in out["payment_err"].lower() or "upgrade" in out["payment_err"].lower()
    dbg_shots = list((get_spark_home() / "debug").glob("canva_*.png"))
    assert len(dbg_shots) >= 1

    # 4. premium skipped & noedit page reported honestly as needs manual edit
    prem_p1 = out["res_prem"]["pages"][0]
    assert "manual edit" in prem_p1["status"]
    assert any("premium" in m.lower() for m in prem_p1["manual_boxes"])

    noedit_p2 = out["res_noedit"]["pages"][1]
    assert noedit_p2["status"] == "needs manual edit"


def test_canva_block_page_stops_immediately_without_retry(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Detect bot-block / RayID page cleanly, save ONE debug screenshot, never retry, and guide to .pptx mode."""
    _setup_env(tmp_path, monkeypatch)
    test_server.reset_mock_form()
    cfg = load_config()
    provider = FakeFillTemplateProvider()
    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)
    blocked_url = f"{test_server.base_url}/canva-mock/design/ORIG_BLOCKED/edit?mode=blocked"

    async def _run_blocked() -> None:
        async with BrowserSession(headless=True, downloads_dir=cfg.downloads_dir, config=cfg) as sess:
            await run_canva_live_fill(
                blocked_url,
                "Blocked test content",
                session=sess,
                provider=provider,
                headless=True,
                pause_range=(0.0, 0.0),
                console=con,
            )

    with pytest.raises(CanvaBlockedError) as exc_info:
        asyncio.run(_run_blocked())

    msg = str(exc_info.value)
    assert "Canva blocked the automated browser, so live editing isn't available." in msg
    assert "Share > Download > Microsoft PowerPoint .pptx" in msg
    assert "spark fill-template --template <file.pptx> --content <your notes>" in msg

    # Exactly 1 request (zero retries) and zero edits attempted
    assert test_server._server._mock_canva_requests == ["/canva-mock/design/ORIG_BLOCKED/edit?mode=blocked"]
    assert test_server._server._mock_canva_edits == []

    # Exactly ONE blocked debug screenshot saved in ~/.spark/debug
    blocked_shots = list((get_spark_home() / "debug").glob("canva_blocked_*.png"))
    assert len(blocked_shots) == 1

    # CLI --test with SPARK_LIVE_TEST=1 & SPARK_TEST_CANVA_URL prints block/export guidance cleanly once
    monkeypatch.setenv("SPARK_LIVE_TEST", "1")
    monkeypatch.setenv("SPARK_TEST_CANVA_URL", "https://example.invalid/mock-test")
    res_live = cli_runner.invoke(app, ["fill-template", "--test", "--mode", "canva-live"])
    assert res_live.exit_code == 0, res_live.output
    clean_live_out = " ".join(re.sub(r"[│╭╮╰╯─]+", " ", re.sub(r"\x1b\[[0-9;]*m", "", res_live.output)).split())
    assert "Canva blocked the automated browser, so live editing isn't available." in clean_live_out
    assert "Microsoft PowerPoint .pptx" in clean_live_out

    # CLI help labels --mode canva-live as unsupported: blocked by Canva
    res_help = cli_runner.invoke(app, ["fill-template", "--help"])
    assert res_help.exit_code == 0
    clean_help = " ".join(re.sub(r"\x1b\[[0-9;]*m", "", res_help.output).split())
    assert "unsupported: blocked by Canva" in clean_help
    assert CANVA_BLOCKED_GUIDANCE in msg

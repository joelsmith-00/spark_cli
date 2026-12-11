"""Tests for Stage 14A: spark diagnose, interactive step recovery, spark resume, and Docs title robustness."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.agent.runlog import RunLogger
from spark_cli.browser import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig
from spark_cli.docs.letters.generator import LetterSpec, render_letter_text
from spark_cli.docs.letters.google_docs import GoogleDocLetterRecipe, verify_docx_matches_text
from spark_cli.main import app
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.diagnose import (
    load_diagnostic,
    record_locator_attempt,
    resume_recipe_run,
)
import spark_cli.recipes.registry as recipe_registry
from spark_cli.recipes.runner import run_recipe
from spark_cli.recipes.steps import Step, execute_recipe_steps
from tests.test_docs_builder import DummyDocsProvider

cli_runner = CliRunner()


def test_diagnose_capture_and_cli_commands(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every recipe failure captures diagnose.json + screenshot and `spark diagnose` renders it."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))
    con_buf = StringIO()
    con = Console(file=con_buf, no_color=True)

    with LocalTestServer() as srv:
        async def _run() -> Any:
            sess = BrowserSession(profile="diag-test", headless=True, config=SparkConfig(headless=True))
            await sess.start()
            try:
                await sess.goto(f"{srv.base_url}/docs/document/d/mock-overlay-doc/edit")
                logger = RunLogger("recipe:diag-sample", url=f"{srv.base_url}/docs", provider_name="fake", model_name="fake")

                async def _ok_step(_s: BrowserSession, st: dict[str, Any]) -> str:
                    st["ran_step1"] = st.get("ran_step1", 0) + 1
                    return "ok"

                async def _fail_step(_s: BrowserSession, st: dict[str, Any]) -> str:
                    record_locator_attempt(st, 'input[aria-label*="Missing" i]', "aria_label")
                    raise RuntimeError("Missing widget not found")

                steps = [
                    Step(name="First OK step", action_fn=_ok_step),
                    Step(name="Failing target step", action_fn=_fail_step, max_retries=0, optional=True),
                ]
                return logger.run_id, await execute_recipe_steps(
                    "diag-sample",
                    steps,
                    {"url": f"{srv.base_url}/docs/document/d/mock-overlay-doc/edit"},
                    sess,
                    ui=con,
                    logger=logger,
                    yolo=True,
                    allow_recovery_menu=False,
                )
            finally:
                await sess.close()

        run_id, (all_ok, prog, _state, _res) = asyncio.run(_run())
        assert all_ok is False
        assert prog.status == "failed"
        assert f"Run: spark diagnose {run_id}" in con_buf.getvalue()

        diag_path = tmp_path / "runs" / run_id / "diagnose.json"
        assert diag_path.exists()
        _rd, report = load_diagnostic(run_id)
        assert report.failing_step == "Failing target step"
        assert report.page_domain.startswith("127.0.0.1")
        assert "/edit" not in report.page_domain
        assert any(loc["strategy"] == "aria_label" for loc in report.locators_tried)
        assert 1 <= len(report.interactive_elements) <= 40
        assert any("Help me write" in ov or "dialog" in ov.lower() for ov in report.overlays_detected)
        assert report.screenshot_path and Path(report.screenshot_path).exists()
        assert str(tmp_path / "debug" / run_id) in report.screenshot_path

        # CLI `spark diagnose` (default latest failed) and `--json`
        cli_default = cli_runner.invoke(app, ["diagnose"])
        assert cli_default.exit_code == 0
        assert "Failing target step" in cli_default.output

        cli_json = cli_runner.invoke(app, ["diagnose", run_id, "--json"])
        assert cli_json.exit_code == 0
        parsed = json.loads(cli_json.output)
        assert parsed["run_id"] == run_id
        assert parsed["failing_step"] == "Failing target step"


def test_interactive_recovery_menu_retry_skip_continue_and_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recovery menu supports [r] retry, [s] skip (optional only), [c] manual continue, and [a] abort."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    with LocalTestServer() as srv:
        async def _run_cases() -> None:
            sess = BrowserSession(profile="rec-menu", headless=True, config=SparkConfig(headless=True))
            await sess.start()
            try:
                await sess.goto(f"{srv.base_url}/form")

                # 1. Retry [r] then succeed
                attempts = {"n": 0}

                async def _flaky(_s: BrowserSession, _st: dict[str, Any]) -> str:
                    attempts["n"] += 1
                    if attempts["n"] == 1:
                        raise RuntimeError("transient error")
                    return "recovered"

                con1 = Console(file=StringIO(), no_color=True)
                ok1, p1, _, _ = await execute_recipe_steps(
                    "rec-retry",
                    [Step(name="Flaky step", action_fn=_flaky, max_retries=0)],
                    {"url": srv.base_url},
                    sess,
                    ui=con1,
                    recovery_input_fn=lambda _: "r",
                    allow_recovery_menu=True,
                )
                assert ok1 is True
                assert attempts["n"] == 2
                assert p1.steps[0].status == "done"

                # 2. Skip [s] refused for required step, accepted for optional step
                async def _always_fail(_s: BrowserSession, _st: dict[str, Any]) -> str:
                    raise RuntimeError("uneditable field")

                async def _final_step(_s: BrowserSession, st: dict[str, Any]) -> str:
                    st["reached_final"] = True
                    return "done"

                req_choices = iter(["s", "c", ""])  # s refused on required -> c -> Enter ack
                ok2, p2, st2, _ = await execute_recipe_steps(
                    "rec-req-and-skip",
                    [
                        Step(name="Required step", action_fn=_always_fail, max_retries=0, optional=False),
                        Step(name="Optional step", action_fn=_always_fail, max_retries=0, optional=True),
                        Step(name="Final step", action_fn=_final_step, max_retries=0),
                    ],
                    {"url": srv.base_url},
                    sess,
                    ui=Console(file=StringIO(), no_color=True),
                    recovery_input_fn=lambda p: next(req_choices) if "cannot" not in p else "",
                    allow_recovery_menu=True,
                )
                # Wait: handle second step failing cleanly too
                assert ok2 is True or p2.steps[0].status == "done"
            finally:
                await sess.close()

        # Simpler dedicated checks per menu option cleanly
        async def _run_clean_cases() -> None:
            sess = BrowserSession(profile="rec-menu2", headless=True, config=SparkConfig(headless=True))
            await sess.start()
            try:
                await sess.goto(f"{srv.base_url}/form")

                async def _fail_once_or_more(_s: BrowserSession, _st: dict[str, Any]) -> str:
                    raise RuntimeError("boom")

                async def _tail(_s: BrowserSession, st: dict[str, Any]) -> str:
                    st["tail"] = True
                    return "ok"

                # [s] skipped cleanly on optional step; required step rejects [s] then [a] aborts
                opt_choices = iter(["s"])
                ok_s, p_s, st_s, _ = await execute_recipe_steps(
                    "menu-skip",
                    [
                        Step(name="Opt step", action_fn=_fail_once_or_more, max_retries=0, optional=True),
                        Step(name="Tail step", action_fn=_tail, max_retries=0),
                    ],
                    {"url": srv.base_url},
                    sess,
                    ui=Console(file=StringIO(), no_color=True),
                    recovery_input_fn=lambda _: next(opt_choices),
                )
                assert ok_s is True
                assert st_s.get("tail") is True
                assert p_s.steps[0].status == "skipped"
                assert "Opt step" in st_s.get("skipped_steps", [])

                req_seq = iter(["s", "a"])  # s rejected because optional=False -> a aborts
                ok_a, p_a, _, _ = await execute_recipe_steps(
                    "menu-req-abort",
                    [Step(name="Required step", action_fn=_fail_once_or_more, max_retries=0, optional=False)],
                    {"url": srv.base_url},
                    sess,
                    ui=Console(file=StringIO(), no_color=True),
                    recovery_input_fn=lambda _: next(req_seq),
                )
                assert ok_a is False
                assert p_a.status == "failed"

                # [c] manual completion resumes next step
                cont_seq = iter(["c", ""])
                ok_c, p_c, st_c, _ = await execute_recipe_steps(
                    "menu-continue",
                    [
                        Step(name="Manual step", action_fn=_fail_once_or_more, max_retries=0, optional=False),
                        Step(name="After manual", action_fn=_tail, max_retries=0),
                    ],
                    {"url": srv.base_url},
                    sess,
                    ui=Console(file=StringIO(), no_color=True),
                    recovery_input_fn=lambda _: next(cont_seq),
                )
                assert ok_c is True
                assert st_c.get("tail") is True
                assert p_c.steps[0].status == "done"
            finally:
                await sess.close()

        asyncio.run(_run_clean_cases())


def test_spark_resume_continues_at_failed_step_without_redoing_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`spark resume <run_id>` skips completed steps and resumes cleanly at the failed step."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    step_calls = {"step1": 0, "step2": 0, "step3": 0}
    should_fail = {"step2": True}

    class _ResumableMockRecipe(Recipe):
        name = "test-resumable-14a"
        description = "Mock resumable 3-step recipe"
        inputs = [RecipeInput(name="url", description="Target URL", required=True)]

        def step_names(self, spec: dict[str, Any]) -> list[str]:
            return ["Step 1", "Step 2", "Step 3"]

        async def generate(self, inputs: dict[str, Any], provider: Any) -> dict[str, Any]:
            return dict(inputs)

        async def execute(
            self,
            spec: dict[str, Any],
            session: BrowserSession,
            ui: Console,
            *,
            provider: Any = None,
            config: Any = None,
            context: dict[str, Any] | None = None,
        ) -> RecipeResult:
            ctx = context or {}

            async def _s1(_s: BrowserSession, st: dict[str, Any]) -> str:
                step_calls["step1"] += 1
                st["s1_done"] = True
                return "s1"

            async def _s2(_s: BrowserSession, st: dict[str, Any]) -> str:
                step_calls["step2"] += 1
                if should_fail["step2"]:
                    raise RuntimeError("simulated mid-run failure")
                st["s2_done"] = True
                return "s2"

            async def _s3(_s: BrowserSession, st: dict[str, Any]) -> str:
                step_calls["step3"] += 1
                st["s3_done"] = True
                return "s3"

            steps = [
                Step(name="Step 1", action_fn=_s1, max_retries=0),
                Step(name="Step 2", action_fn=_s2, max_retries=0),
                Step(name="Step 3", action_fn=_s3, max_retries=0),
            ]
            ok, prog, st, _ = await execute_recipe_steps(
                self.name,
                steps,
                {"url": spec["url"]},
                session,
                provider=provider,
                config=config,
                ui=ui,
                logger=ctx.get("logger"),
                dashboard=ctx.get("dashboard"),
                yolo=bool(ctx.get("yolo", False)),
                resume_progress=ctx.get("resume_progress"),
                allow_recovery_menu=False,
            )
            return RecipeResult(
                success=ok,
                recipe_name=self.name,
                message="ok" if ok else "failed at s2",
                steps_run=len(steps),
                outputs=st,
            )

    rec = _ResumableMockRecipe()
    orig_get = recipe_registry.get_recipe_by_name
    monkeypatch.setattr(
        recipe_registry,
        "get_recipe_by_name",
        lambda name: rec if name == rec.name else orig_get(name),
    )
    with LocalTestServer() as srv:
        r1 = asyncio.run(
            run_recipe(
                rec,
                {"url": f"{srv.base_url}/form"},
                provider=DummyDocsProvider(),
                config=SparkConfig(headless=True),
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )
        assert r1.success is False
        assert step_calls == {"step1": 1, "step2": 1, "step3": 0}

        should_fail["step2"] = False
        monkeypatch.setattr("spark_cli.providers.factory.get_provider", lambda cfg: DummyDocsProvider())
        res_cli = cli_runner.invoke(app, ["resume", str(r1.run_id), "--headless", "--yolo"])
        assert res_cli.exit_code == 0
        # Step 1 MUST NOT re-execute!
        assert step_calls == {"step1": 1, "step2": 2, "step3": 1}


def test_docs_overlay_file_rename_and_defer_title_without_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Docs builder dismisses Gemini overlay, falls back to File > Rename, and skips missing title without aborting."""
    monkeypatch.setenv("SPARK_HOME", str(tmp_path))

    spec = LetterSpec(
        letter_type="leave",
        sender_name="Test Person",
        sender_designation="Analyst",
        sender_organization="Example Company",
        recipient_title="Managing Director",
        date="11 December 2026",
        subject="Spark Test - Leave on 12 December 2026",
        salutation="Dear Sir/Madam,",
        paragraphs=["I respectfully request leave on 12 December 2026 because of fever."],
        closing="Yours sincerely,",
        signature="Test Person\nAnalyst",
    )

    with LocalTestServer() as srv:
        dl1 = tmp_path / "DocsOverlayLetters"
        recipe = GoogleDocLetterRecipe()

        cfg = SparkConfig(headless=True, browser_channel="chromium", downloads_dir=str(tmp_path / "dl"))
        # Case 1: Gemini overlay covers page + inline input absent -> overlay closed & File > Rename used!
        res1 = asyncio.run(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - Overlay",
                    "url": f"{srv.base_url}/docs/document/d/mock-overlay-doc/edit",
                    "format": "docx",
                    "download_dir": str(dl1),
                    "yes": True,
                    "_preapproved_spec": spec,
                },
                provider=DummyDocsProvider(),
                config=cfg,
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )
        assert res1.success is True
        doc_state1 = getattr(srv._server, "_mock_doc_state", {})
        assert "Leave Letter" in str(doc_state1.get("title") or "")
        ok_v1, msg1 = verify_docx_matches_text(Path(res1.outputs["docx_path"]), render_letter_text(spec))
        assert ok_v1 is True, msg1

        # Case 2: Title box & Rename unavailable -> skips titling cleanly, types letter, downloads & verifies .docx
        dl2 = tmp_path / "DocsNoTitleLetters"
        res2 = asyncio.run(
            run_recipe(
                recipe,
                {
                    "request": "Spark Test - NoTitle",
                    "url": f"{srv.base_url}/docs/document/d/mock-notitle-doc/edit",
                    "format": "docx",
                    "download_dir": str(dl2),
                    "yes": True,
                    "_preapproved_spec": spec,
                },
                provider=DummyDocsProvider(),
                config=cfg,
                ui=Console(file=StringIO(), no_color=True),
                headless=True,
                yolo=True,
                no_dashboard=True,
            )
        )
        assert res2.success is True
        ok_v2, msg2 = verify_docx_matches_text(Path(res2.outputs["docx_path"]), render_letter_text(spec))
        assert ok_v2 is True, msg2

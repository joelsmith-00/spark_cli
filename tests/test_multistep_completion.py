"""Multi-step completion, post-conditions, sequential sub-goals, and artifact checks (Stage 14C)."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
import os
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest
from rich.console import Console

from spark_cli.agent.loop import run_task
from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import SparkConfig, ensure_spark_home
from spark_cli.providers.base import BaseProvider
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.data_scraper import DataScraperRecipe
from spark_cli.recipes.runner import run_recipe
from spark_cli.recipes.steps import Step, execute_recipe_steps


@pytest.fixture
def test_server() -> Iterator[LocalTestServer]:
    with LocalTestServer() as srv:
        yield srv


def _find_element_id(prompt: str, label_substr: str, role_hint: str = "") -> Optional[int]:
    for line in prompt.splitlines():
        if not line.startswith("["):
            continue
        if label_substr.lower() not in line.lower():
            continue
        if role_hint and role_hint.lower() not in line.lower():
            continue
        try:
            return int(line.split("]", 1)[0][1:])
        except ValueError:
            continue
    return None


class MultiStepScriptedProvider(BaseProvider):
    """Scripted provider driven by snapshot elements & sub-goal state."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[dict[str, Any]] = []

    @property
    def name(self) -> str:
        return "fake-multistep"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return self.chat_json(messages, json_schema or {})

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.1,
    ) -> str:
        self.calls.append({"messages": messages, "schema": schema})
        return self._handler(messages, schema)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.1] * 8 for _ in texts]


def test_recipe_artifact_verification_and_step_postcondition_refuse_missing_file(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing output artifacts fail execute_recipe_steps and Recipe.verify()."""
    monkeypatch.setenv(
        "PLAYWRIGHT_BROWSERS_PATH",
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or str(Path.home() / ".cache" / "ms-playwright"),
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(headless=True, safe_mode=True)
    con = Console(file=StringIO(), no_color=True)

    # 1. Step check_fn failure + missing artifact blocks completion
    missing_file = tmp_path / "does_not_exist.txt"

    async def _bad_step(sess: BrowserSession, state: dict[str, Any]) -> str:
        state["output_path"] = str(missing_file)
        return str(missing_file)

    async def _run_steps_case() -> tuple[bool, Any]:
        async with BrowserSession(profile="ms_t1", headless=True, channel="chromium") as sess:
            await sess.start()
            steps = [Step(name="Write expected file", action_fn=_bad_step, max_retries=0)]
            ok, prog, _, _ = await execute_recipe_steps(
                recipe_name="missing-art-test",
                steps=steps,
                inputs={},
                session=sess,
                provider=MultiStepScriptedProvider(lambda m, s: "{}"),
                config=cfg,
                ui=con,
                yolo=True,
            )
            return ok, prog

    ok, prog = asyncio.run(_run_steps_case())
    assert ok is False
    assert prog.status == "failed"

    # 2. Base Recipe.verify() catches missing or 0-byte result files via run_recipe
    class PhantomArtifactRecipe(Recipe):
        name = "phantom-artifact"
        description = "Claims success without existing file"
        keywords = []
        inputs: list[RecipeInput] = []

        async def generate(self, inputs: dict[str, Any], provider: BaseProvider) -> dict[str, Any]:
            return {}

        async def execute(
            self,
            spec: dict[str, Any],
            session: BrowserSession,
            ui: Console,
            *,
            provider: Optional[BaseProvider] = None,
            config: Optional[SparkConfig] = None,
            context: Optional[dict[str, Any]] = None,
        ) -> RecipeResult:
            return RecipeResult(
                success=True,
                recipe_name=self.name,
                message="Claimed done",
                files=[str(tmp_path / "never_created.docx")],
            )

    async def _run_phantom() -> RecipeResult:
        async with BrowserSession(profile="ms_ph", headless=True, channel="chromium") as sess:
            return await run_recipe(
                PhantomArtifactRecipe(),
                {},
                session=sess,
                provider=MultiStepScriptedProvider(lambda m, s: "{}"),
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
            )

    res = asyncio.run(_run_phantom())
    assert res.success is False
    assert "Verification failed" in res.message

    # 3. Real DataScraperRecipe has deterministic post-conditions & verifies artifacts exist
    ds = DataScraperRecipe()

    async def _run_ds() -> RecipeResult:
        async with BrowserSession(profile="ms_ds", headless=True, channel="chromium") as sess:
            await sess.start()
            return await ds.execute(
                {"url": f"{test_server.base_url}/", "out": "test_scrape", "max_rows": 10},
                sess,
                con,
                provider=MultiStepScriptedProvider(lambda m, s: "{}"),
                config=cfg,
                context={"yolo": True},
            )

    ds_res = asyncio.run(_run_ds())
    if ds_res.success:
        assert all(Path(f).is_file() and Path(f).stat().st_size > 0 for f in ds_res.files)


def test_wizard_subgoals_shop_without_paying_and_extract_autofinish(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify /wizard multi-step advance, /shop checkout refusal, /download artifact gate, and Extract auto-finish."""
    monkeypatch.setenv(
        "PLAYWRIGHT_BROWSERS_PATH",
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or str(Path.home() / ".cache" / "ms-playwright"),
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(headless=True, safe_mode=True)
    con = Console(file=StringIO(), no_color=True)

    # 1. Multi-step /wizard with leading navigation subgoal auto-marked done
    def _wiz_handler(messages: list[dict[str, Any]], schema: dict[str, Any]) -> str:
        sys_m = messages[0]["content"].lower()
        usr_m = messages[-1]["content"]
        if "sub-goals" in sys_m:
            return json.dumps(
                {
                    "subgoals": [
                        "Open wizard page",
                        "Fill Step 1 Full Name and click Next",
                        "Fill Step 2 Role and click Next",
                        "Submit Wizard",
                    ],
                    "start_url": f"{test_server.base_url}/wizard",
                }
            )
        if "verify if the browser task" in sys_m:
            return json.dumps({"done": "Wizard Completed Successfully" in usr_m, "reason": "ok"})
        if "decide if the current sub-goal" in sys_m or '"done": true' in sys_m:
            return json.dumps({"done": True})

        if "Step 1 of 3" in usr_m:
            if "Full Name" in usr_m and '"Test Person"' not in usr_m and 'Fields filled: Full Name="Test Person"' not in usr_m:
                fid = _find_element_id(usr_m, "Full Name") or 1
                return json.dumps({"action": "type", "id": fid, "text": "Test Person", "clear": True})
            nxt = _find_element_id(usr_m, "Next") or 2
            return json.dumps({"action": "click", "id": nxt})
        if "Step 2 of 3" in usr_m:
            if "Role" in usr_m and 'Role="Engineer"' not in usr_m:
                rid = _find_element_id(usr_m, "Role") or 1
                return json.dumps({"action": "type", "id": rid, "text": "Engineer", "clear": True})
            nxt = _find_element_id(usr_m, "Next") or 2
            return json.dumps({"action": "click", "id": nxt})
        if "Step 3 of 3" in usr_m:
            sub = _find_element_id(usr_m, "Submit Wizard") or 1
            return json.dumps({"action": "click", "id": sub})
        return json.dumps({"action": "finish", "success": True, "result": "Wizard Completed"})

    wiz_prov = MultiStepScriptedProvider(_wiz_handler)

    async def _run_wiz() -> tuple[Any, dict[str, Any]]:
        async with BrowserSession(profile="ms_wiz", headless=True, channel="chromium") as sess:
            await sess.start()
            res = await run_task(
                task="Open wizard page, enter Full Name Test Person, next, Role Engineer, next, and submit wizard",
                url=f"{test_server.base_url}/wizard",
                session=sess,
                provider=wiz_prov,
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
                max_steps=10,
            )
            st = dict(getattr(test_server._server, "_mock_accept_state", {}) or {})
            return res, st

    wiz_res, wiz_state = asyncio.run(_run_wiz())
    assert wiz_res.success is True
    assert wiz_res.steps <= 7
    # Leading nav subgoal should be marked done before step 1, so step 1 did NOT emit goto
    assert not any(
        "SUB-GOAL PROGRESS: [1/" in c["messages"][-1]["content"]
        for c in wiz_prov.calls
        if "CURRENT SUB-GOAL:" in c["messages"][-1]["content"]
    )
    assert wiz_state.get("wizard_completed") is True
    assert wiz_state.get("wizard_name") == "Test Person"

    # 2. /shop "without paying" refuses click on "Checkout (Pay Now)"
    def _shop_handler(messages: list[dict[str, Any]], schema: dict[str, Any]) -> str:
        sys_m = messages[0]["content"].lower()
        usr_m = messages[-1]["content"]
        if "sub-goals" in sys_m:
            return json.dumps({"subgoals": ["Add item to cart", "Finish without checkout"]})
        if "verify if the browser task" in sys_m:
            return json.dumps({"done": "Cart: 1 item" in usr_m, "reason": "Cart has 1 item"})
        if "decide if the current sub-goal" in sys_m:
            return json.dumps({"done": True})
        if "Cart: 0 items" in usr_m:
            btn = _find_element_id(usr_m, "Add to Cart") or 1
            return json.dumps({"action": "click", "id": btn})
        # Model foolishly attempts Checkout once, then sees refusal and calls finish
        if "task explicitly forbids checkout" not in usr_m.lower():
            pay_btn = _find_element_id(usr_m, "Checkout")
            if pay_btn is not None:
                return json.dumps({"action": "click", "id": pay_btn})
        return json.dumps({"action": "finish", "success": True, "result": "Added to cart without paying."})

    async def _run_shop() -> tuple[Any, dict[str, Any]]:
        if test_server._server is not None:
            setattr(test_server._server, "_mock_accept_state", {})
        async with BrowserSession(profile="ms_shop", headless=True, channel="chromium") as sess:
            await sess.start()
            res = await run_task(
                task="Add Spark Mechanical Keyboard to cart without paying or clicking Checkout",
                url=f"{test_server.base_url}/shop",
                session=sess,
                provider=MultiStepScriptedProvider(_shop_handler),
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
                max_steps=6,
            )
            return res, dict(getattr(test_server._server, "_mock_accept_state", {}) or {})

    shop_res, shop_state = asyncio.run(_run_shop())
    assert shop_res.success is True
    assert shop_state.get("cart_count") == 1
    assert shop_state.get("paid") is False

    # 3. Extract-only task auto-completes cleanly in 1 step instead of repeating forever
    def _extract_handler(messages: list[dict[str, Any]], schema: dict[str, Any]) -> str:
        sys_m = messages[0]["content"].lower()
        if "sub-goals" in sys_m:
            return json.dumps({"subgoals": ["Extract page text"]})
        return json.dumps({"action": "extract", "what": "text"})

    async def _run_extract() -> Any:
        async with BrowserSession(profile="ms_ext", headless=True, channel="chromium") as sess:
            await sess.start()
            return await run_task(
                task="Extract the visible text on this page",
                url=f"{test_server.base_url}/",
                session=sess,
                provider=MultiStepScriptedProvider(_extract_handler),
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
                max_steps=10,
            )

    ext_res = asyncio.run(_run_extract())
    assert ext_res.success is True
    assert ext_res.steps == 1

    # 4. Download task refuses premature FinishAction until DownloadAction saves file on disk
    dl_attempts = {"finish_tries": 0}

    def _dl_handler(messages: list[dict[str, Any]], schema: dict[str, Any]) -> str:
        sys_m = messages[0]["content"].lower()
        usr_m = messages[-1]["content"]
        if "sub-goals" in sys_m:
            return json.dumps({"subgoals": ["Download sample file", "Finish"]})
        if "verify if the browser task" in sys_m:
            return json.dumps({"done": True, "reason": "Verified"})
        if "decide if the current sub-goal" in sys_m:
            return json.dumps({"done": True})
        if "Downloaded spark_test.txt" in usr_m:
            return json.dumps({"action": "finish", "success": True, "result": "Downloaded"})
        if dl_attempts["finish_tries"] == 0:
            dl_attempts["finish_tries"] += 1
            return json.dumps({"action": "finish", "success": True, "result": "Claimed done too early"})
        dl_id = _find_element_id(usr_m, "Download") or 1
        return json.dumps({"action": "download", "id": dl_id})

    async def _run_dl() -> Any:
        async with BrowserSession(
            profile="ms_dl",
            headless=True,
            channel="chromium",
            downloads_dir=tmp_path / "dl",
        ) as sess:
            await sess.start()
            return await run_task(
                task="Download the sample file",
                url=f"{test_server.base_url}/",
                session=sess,
                provider=MultiStepScriptedProvider(_dl_handler),
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
                out_dir=str(tmp_path / "dl"),
                max_steps=6,
            )

    dl_res = asyncio.run(_run_dl())
    assert dl_attempts["finish_tries"] == 1
    assert dl_res.success is True
    assert dl_res.files and Path(dl_res.files[0]).is_file()


def test_fill_only_fastpath_turn_completes_without_submit(
    test_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fill-only prompt (/chat turn 2 style) completes in step 1 without stalling or inventing extra fields."""
    monkeypatch.setenv(
        "PLAYWRIGHT_BROWSERS_PATH",
        os.environ.get("PLAYWRIGHT_BROWSERS_PATH") or str(Path.home() / ".cache" / "ms-playwright"),
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    cfg = SparkConfig(headless=True, safe_mode=True)
    con = Console(file=StringIO(), no_color=True)

    def _fill_only_handler(messages: list[dict[str, Any]], schema: dict[str, Any]) -> str:
        sys_m = messages[0]["content"].lower()
        usr_m = messages[-1]["content"]
        if "sub-goals" in sys_m:
            return json.dumps({"subgoals": ["Fill Full Name"]})
        if "extract values from the user task" in sys_m:
            mapping: dict[str, Any] = {}
            for line in usr_m.splitlines():
                if 'id="' not in line:
                    continue
                fid = line.split('id="', 1)[1].split('"', 1)[0]
                mapping[fid] = "Test Person" if 'label="Full Name"' in line else None
            return json.dumps(mapping)
        return json.dumps({"action": "finish", "success": True, "result": "Filled"})

    async def _run_chat_turn() -> tuple[Any, dict[str, str]]:
        async with BrowserSession(profile="ms_fp", headless=True, channel="chromium") as sess:
            await sess.start()
            res = await run_task(
                task="fill Full Name with Test Person",
                url=f"{test_server.base_url}/form",
                session=sess,
                provider=MultiStepScriptedProvider(_fill_only_handler),
                config=cfg,
                ui=con,
                headless=True,
                yolo=True,
                no_dashboard=True,
                fastpath=True,
                max_steps=6,
            )
            dom = await sess.page.evaluate(
                "() => ({name: document.getElementById('f-name').value, email: document.getElementById('f-email').value})"
            )
            return res, dom

    fp_res, fp_dom = asyncio.run(_run_chat_turn())
    assert fp_res.success is True
    assert fp_res.steps == 1
    assert fp_dom == {"name": "Test Person", "email": ""}

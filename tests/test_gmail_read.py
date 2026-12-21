"""Tests for Stage 8G-1: read-only Gmail search, explanation, actions, attachments, and security."""

from __future__ import annotations

import asyncio
from io import StringIO
import json
from pathlib import Path
from typing import Any, Optional
from unittest.mock import patch

import pytest
from rich.console import Console
from typer.testing import CliRunner

from spark_cli.browser.session import BrowserSession
from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, get_spark_home, load_config
from spark_cli.mail.reader import (
    assert_gmail_read_only,
    collapse_quoted_and_signatures,
    download_mail_attachments,
    draft_reply_terminal,
    extract_mail_actions,
    open_and_explain_mail,
    search_gmail,
    translate_nl_to_gmail_query,
)
from spark_cli.main import app
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.store import RAGStore
from spark_cli.safety.paths import add_allowed_root, list_allowed_roots

cli_runner = CliRunner()


class FakeGmailProvider(BaseProvider):
    """Deterministic fake provider for query translation, gist, explanation, and reply draft."""

    @property
    def name(self) -> str:
        return "fake-gmail"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        user_msg = "\n".join(str(m.get("content", "")) for m in messages)
        if "draft" in "\n".join(str(m.get("content", "")) for m in messages).lower() or "reply points" in user_msg.lower():
            return "Hello,\n\nThank you for the update. Confirming my seating slot.\n\nBest regards,"
        return "Revised exam timetable requires seating confirmation."

    def chat_json(
        self,
        messages: list[dict[str, Any]],
        schema: dict[str, Any],
        temperature: float = 0.0,
    ) -> str:
        props = schema.get("properties", {}) if isinstance(schema, dict) else {}
        user_msg = "\n".join(str(m.get("content", "")) for m in messages).lower()
        if "query" in props:
            if "exam timetable" in user_msg:
                return json.dumps({"query": 'subject:(exam timetable) OR "exam timetable"'})
            if "this week" in user_msg:
                return json.dumps({"query": "from:office newer_than:7d"})
            return json.dumps({"query": "newer_than:7d"})
        if "what_it_says" in props:
            return json.dumps(
                {
                    "what_it_says": "The academic office published the updated exam timetable.",
                    "required_from_user": ["Confirm your seating slot"],
                    "deadlines": ["10 December 2026"],
                }
            )
        return "{}"

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[0.0] * 4 for _ in texts]


@pytest.fixture(scope="module")
def test_server() -> LocalTestServer:
    with LocalTestServer() as srv:
        yield srv


def _setup_mail_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    dl = tmp_path / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    add_allowed_root(str(dl))
    return dl


def test_read_only_guard_and_quote_collapsing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read-only guard blocks mutating actions; quote/signature collapsing strips replies & footers."""
    _setup_mail_env(tmp_path, monkeypatch)

    for verb in ("Send", "Reply", "Forward", "Delete", "Archive", "Labels", "Report spam"):
        with pytest.raises(PermissionError, match="READ-ONLY"):
            assert_gmail_read_only(verb)

    raw_body = (
        "Hello Team,\n"
        "Please submit the report by Friday.\n\n"
        "-- \n"
        "Sender Name\n"
        "CONFIDENTIALITY NOTICE: Do not share.\n"
        "On Mon, Dec 1, 2026 someone wrote:\n"
        "> Old quoted email text that should vanish.\n"
    )
    collapsed = collapse_quoted_and_signatures(raw_body)
    assert "Please submit the report by Friday." in collapsed
    assert "Old quoted email text" not in collapsed
    assert "CONFIDENTIALITY NOTICE" not in collapsed
    assert "Sender Name" not in collapsed


def test_mock_gmail_search_cap_explain_injection_attachments_and_privacy(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify query preview, 25-result cap, chunked explain, injection defense, attachments, and zero mail storage."""
    _setup_mail_env(tmp_path, monkeypatch)
    test_server.reset_mock_form()
    cfg = load_config()
    mail_url = f"{test_server.base_url}/mail"
    fake = FakeGmailProvider()

    # Query translation
    q_tt = translate_nl_to_gmail_query("mails about the exam timetable", provider=fake)
    assert "exam timetable" in q_tt.lower()

    buf = StringIO()
    con = Console(file=buf, force_terminal=False, no_color=True, width=140)

    async def _run_mail_flows() -> dict[str, Any]:
        async with BrowserSession(headless=True, downloads_dir=cfg.downloads_dir, config=cfg) as sess:
            # 1. Declining confirmation before search cancels cleanly
            cancelled = await search_gmail(
                sess,
                "mails about the exam timetable",
                url=mail_url,
                provider=fake,
                yes=False,
                headless=True,
                console=con,
                input_fn=lambda _p: "n",
            )
            assert cancelled["cancelled"] is True
            assert "exam timetable" in buf.getvalue().lower()

            # 2. Default cap of 25 results on broad search (mock server has 33 messages)
            sr_25 = await search_gmail(
                sess,
                "newer_than:7d",
                url=mail_url,
                max_results=25,
                provider=fake,
                yes=True,
                headless=True,
                console=con,
            )
            assert len(sr_25["results"]) == 25

            # 3. Search specifically for timetable and explain msg #1
            sr_tt = await search_gmail(
                sess,
                "mails about the exam timetable",
                url=mail_url,
                provider=fake,
                yes=True,
                headless=True,
                console=con,
            )
            assert len(sr_tt["results"]) >= 1
            exp1 = await open_and_explain_mail(
                sess,
                1,
                url=mail_url,
                provider=fake,
                headless=True,
                console=con,
            )

            # 4. Explain message #2 containing prompt injection -> stripped, zero mutations
            sr_all = await search_gmail(
                sess,
                "newer_than:7d",
                url=mail_url,
                max_results=5,
                provider=fake,
                yes=True,
                headless=True,
                console=con,
            )
            exp2 = await open_and_explain_mail(
                sess,
                2,
                url=mail_url,
                provider=fake,
                headless=True,
                console=con,
            )

            # 5. Actions extraction
            actions = await extract_mail_actions(
                sess,
                since="7d",
                url=mail_url,
                provider=fake,
                headless=True,
                console=con,
            )

            # 6. Attachments download into ~/Documents/MailAttachments (blocks .exe)
            att_dest = tmp_path / "Documents" / "MailAttachments"
            att_res = await download_mail_attachments(
                sess,
                1,
                download=True,
                dest=att_dest,
                yes=True,
                url=mail_url,
                headless=True,
                console=con,
            )

            # 7. Draft reply in terminal only
            draft_res = await draft_reply_terminal(
                sess,
                1,
                points="Confirming seating slot",
                url=mail_url,
                provider=fake,
                headless=True,
                console=con,
            )

            return {
                "exp1": exp1,
                "exp2": exp2,
                "actions": actions,
                "att_res": att_res,
                "att_dest": att_dest,
                "draft_res": draft_res,
                "mutations": list(getattr(test_server._server, "_mock_gmail_mutations", [])),
            }

    out = asyncio.run(_run_mail_flows())

    # Zero Gmail mutations even with injection text in m2
    assert out["mutations"] == []
    assert out["exp2"]["injection_stripped"] is True

    # Explanation #1 extracted required action, deadline, and attachment list
    assert "exam timetable" in out["exp1"]["what_it_says"].lower()
    assert "Confirm your seating slot" in out["exp1"]["required_from_user"]
    assert "10 December 2026" in out["exp1"]["deadlines"]
    assert "exam_timetable.pdf" in out["exp1"]["attachments"]
    assert "marks it as read" in buf.getvalue().lower()

    # Action extraction surfaced deadline/request emails
    assert any("Exam Timetable" in a["subject"] or "Deadline" in a["subject"] for a in out["actions"])

    # Attachments: PDF saved, .exe blocked!
    att_statuses = {a["name"]: a["status"] for a in out["att_res"]["attachments"]}
    assert att_statuses["exam_timetable.pdf"] == "downloaded"
    assert att_statuses["viewer_tool.exe"] == "blocked_executable"
    assert (out["att_dest"] / "exam_timetable.pdf").exists()
    assert not (out["att_dest"] / "viewer_tool.exe").exists()
    assert str(out["att_dest"].resolve()) in list_allowed_roots()

    # Draft reply generated as text only
    assert "Confirming my seating slot" in out["draft_res"]["draft"]

    # Nothing stored: no mail text in RAG or mail_nav.json
    rag = RAGStore()
    for col in rag.list_collections():
        if col["name"] in ("documents", "past_runs"):
            assert col["count"] == 0
    nav_text = (get_spark_home() / "mail_nav.json").read_text(encoding="utf-8")
    assert "Exam Timetable" not in nav_text
    assert "seating slot" not in nav_text


def test_mail_cli_commands(
    test_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`spark mail`, `spark mail open`, `spark mail actions`, `spark mail attachments`, `spark mail draft-reply` work."""
    _setup_mail_env(tmp_path, monkeypatch)
    fake = FakeGmailProvider()
    mail_url = f"{test_server.base_url}/mail"

    with patch("spark_cli.providers.factory.get_provider", return_value=fake):
        r_search = cli_runner.invoke(
            app,
            ["mail", "what mails came this week", "--url", mail_url, "--yes", "--headless"],
        )
        assert r_search.exit_code == 0, r_search.output
        assert "Updated Exam" in r_search.output and "Timetable" in r_search.output

        r_open = cli_runner.invoke(
            app,
            ["mail", "open", "1", "--url", mail_url, "--headless"],
        )
        assert r_open.exit_code == 0, r_open.output
        assert "Mail Explanation" in r_open.output

        r_act = cli_runner.invoke(
            app,
            ["mail", "actions", "--since", "7d", "--url", mail_url, "--headless"],
        )
        assert r_act.exit_code == 0, r_act.output

        r_draft = cli_runner.invoke(
            app,
            ["mail", "draft-reply", "1", "--points", "Confirming slot", "--url", mail_url, "--headless"],
        )
        assert r_draft.exit_code == 0, r_draft.output
        assert "Terminal preview only" in r_draft.output


def test_gmail_recipe_explain_ordinal_word_second_mail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`explain the second mail` routes to gmail-search and opens index 2 cleanly."""
    from spark_cli.recipes.registry import extract_recipe_inputs, get_recipe_by_name, match_recipe

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    ensure_spark_home()
    recipe, score = match_recipe("explain the second mail", provider=None)
    assert recipe is not None and recipe.name == "gmail-search" and score >= 0.5
    with LocalTestServer() as srv:
        mail_url = f"{srv.base_url}/mail"
        rec = get_recipe_by_name("gmail-search")
        assert rec is not None
        inp = asyncio.run(extract_recipe_inputs(rec, "explain the second mail", mail_url, FakeGmailProvider()))
        inp["url"] = mail_url
        out_con = Console(file=StringIO(), no_color=True)
        async def _run() -> Any:
            async with BrowserSession(headless=True, downloads_dir=str(tmp_path), config=load_config()) as sess:
                return await rec.execute(inp, sess, out_con, provider=FakeGmailProvider())
        res = asyncio.run(_run())
        assert res.success is True
        assert res.outputs.get("index") == 2


def test_gmail_strips_unasked_operators_and_skips_sidebar_h2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Translator strips unrequested has:attachment/is:unread/newer_than; reader prefers h2.hP over sidebar <h2>Search</h2>."""
    from spark_cli.mail.reader import _open_message_element, translate_nl_to_gmail_query
    from spark_cli.providers.base import BaseProvider

    _setup_mail_env(tmp_path, monkeypatch)

    class HallucinatingOpProv(BaseProvider):
        name = "fake-op"
        supports_vision = False
        def chat(self, messages, json_schema=None): return "Short summary"
        def chat_json(self, messages, schema, temperature=0.0):
            return json.dumps({"query": "has:attachment is:unread newer_than:7d exam"})
        def embed(self, text): return [0.1] * 4

    q = translate_nl_to_gmail_query("mails about exam", provider=HallucinatingOpProv())
    assert q == "exam"

    html_doc = """<!doctype html><html><body>
      <nav><h2>Search</h2></nav>
      <main role="main">
        <div role="row" data-mail-id="m1"><span class="bog">Old Mail</span></div>
        <div role="row" data-mail-id="m2"><span class="bog">Semester Exam Notice</span></div>
        <h2 class="hP">Semester Exam Notice</h2>
        <span class="gD">Controller</span><span class="g3">Dec 21</span>
        <div class="a3s">Exams start next Monday.</div>
      </main>
    </body></html>"""

    async def _open_check() -> dict[str, Any]:
        async with BrowserSession(headless=True, downloads_dir=str(tmp_path), config=load_config()) as sess:
            await sess.page.set_content(html_doc)
            return await _open_message_element(sess, 2, url="about:blank", console=Console(file=StringIO(), no_color=True))

    async def _noop_login(*args: Any, **kwargs: Any) -> None:
        return None

    with patch("spark_cli.mail.reader._ensure_gmail_logged_in", side_effect=_noop_login):
        msg = asyncio.run(_open_check())
    assert msg["subject"] == "Semester Exam Notice"
    assert "Exams start" in msg["body"]

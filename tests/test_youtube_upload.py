"""Mock-Studio and unit tests for Part 7.5C youtube-upload recipe."""

from __future__ import annotations

import asyncio
import csv
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from spark_cli.browser.test_page import LocalTestServer
from spark_cli.config import ensure_spark_home, load_config
from spark_cli.providers.base import BaseProvider
from spark_cli.queue import load_queue
from spark_cli.recipes.registry import extract_recipe_inputs
from spark_cli.recipes.runner import run_recipe
from spark_cli.recipes.youtube_upload import (
    YouTubeUploadRecipe,
    _run_youtube_upload_queue,
    prompt_made_for_kids,
)
from spark_cli.safety import add_allowed_root


class FakeYouTubeProvider(BaseProvider):
    """Deterministic fake provider (ensures 3B never guesses made_for_kids)."""

    name = "fake"
    model = "fake-3b"

    def chat(self, messages, **kwargs) -> str:  # type: ignore[override]
        return '{"folder": null, "visibility": "public", "made_for_kids": "yes"}'

    def chat_json(self, messages, schema, temperature=0.0) -> str:  # type: ignore[override]
        # Intentionally try returning made_for_kids/public to prove deterministic code overrides LLM!
        return '{"folder": null, "visibility": "public", "made_for_kids": "yes"}'

    def embed(self, texts):  # type: ignore[override]
        return [[0.1, 0.2] for _ in texts]

    def health_check(self) -> tuple[bool, str]:
        return True, "ok"

    def supports_vision(self) -> bool:
        return False


@pytest.fixture
def studio_server():
    with LocalTestServer() as srv:
        yield srv


def _make_dummy_videos(folder: Path, names: list[str]) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for idx, n in enumerate(names, 1):
        p = folder / n
        # Unique bytes per dummy video so SHA-256 differs cleanly
        p.write_bytes(f"DUMMY_MP4_HEADER_{idx}_{n}".encode("utf-8") * 16)
        out.append(p)
    return out


def test_made_for_kids_required_never_guessed_and_private_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Agent never guesses made_for_kids, visibility defaults to private, and missing prompts user."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    vid_dir = tmp_path / "Videos" / "YouTube"
    _make_dummy_videos(vid_dir, ["demo_clip.mp4"])
    add_allowed_root(str(vid_dir))

    recipe = YouTubeUploadRecipe()
    extracted = asyncio.run(
        extract_recipe_inputs(
            recipe,
            f"upload all videos in {vid_dir} to youtube",
            None,
            FakeYouTubeProvider(),
        )
    )
    assert extracted["visibility"] == "private"
    assert extracted["made_for_kids"] is None
    assert str(vid_dir) in extracted["folder"]

    # generate() must fail if made_for_kids wasn't answered
    with pytest.raises(ValueError, match="made-for-kids"):
        asyncio.run(recipe.generate(extracted, FakeYouTubeProvider()))

    # prompt_made_for_kids rejects invalid input and accepts 'no'
    answers = iter(["maybe", "no"])
    picked = prompt_made_for_kids(input_fn=lambda _p: next(answers))
    assert picked == "no"


def test_youtube_upload_batch_order_verify_and_skip_duplicates(
    studio_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify preview, strict one-at-a-time Studio upload, Content verification, CSV export, and duplicate skip."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()
    studio_server.reset_mock_form()

    vid_dir = tmp_path / "yt_batch"
    _make_dummy_videos(vid_dir, ["01_intro_clip.mp4", "02_second_clip.mkv"])
    add_allowed_root(str(vid_dir))

    res = asyncio.run(
        run_recipe(
            YouTubeUploadRecipe(),
            {
                "folder": str(vid_dir),
                "made_for_kids": "no",
                "studio_url": f"{studio_server.base_url}/studio?hl=en",
                "yes": True,
                "backoff_base_s": 0.0,
            },
            provider=FakeYouTubeProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
        )
    )
    assert res.success is True, res.message
    uploaded = studio_server._server._mock_studio_videos  # type: ignore[union-attr]
    assert len(uploaded) == 2
    assert uploaded[0]["title"] == "01 intro clip"
    assert uploaded[0]["visibility"] == "private"
    assert uploaded[0]["made_for_kids"] == "no"
    assert uploaded[1]["title"] == "02 second clip"

    csv_path = Path(res.outputs["csv_path"])
    assert csv_path.exists()
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 2
    assert csv_rows[0]["status"] == "done"
    assert csv_rows[0]["url"].startswith("https://youtu.be/mockVid")

    # Second run skips already-uploaded files by SHA-256 hash without touching Studio
    studio_server.reset_mock_form()
    res2 = asyncio.run(
        run_recipe(
            YouTubeUploadRecipe(),
            {
                "folder": str(vid_dir),
                "made_for_kids": "no",
                "studio_url": f"{studio_server.base_url}/studio?hl=en",
                "yes": True,
                "backoff_base_s": 0.0,
            },
            provider=FakeYouTubeProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
        )
    )
    assert res2.success is True
    assert len(studio_server._server._mock_studio_videos) == 0  # type: ignore[union-attr]
    assert all(r["status"] == "skipped" for r in res2.outputs["results"])


def test_public_visibility_requires_dangerous_confirmation(
    studio_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Setting visibility=public invokes DANGEROUS confirm_action even when preview --yes was passed."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()

    vid_dir = tmp_path / "pub_vids"
    _make_dummy_videos(vid_dir, ["public_test.mp4"])
    add_allowed_root(str(vid_dir))

    with patch("spark_cli.recipes.youtube_upload.ask_action_confirmation", return_value="n") as mock_confirm:
        res = asyncio.run(
            run_recipe(
                YouTubeUploadRecipe(),
                {
                    "folder": str(vid_dir),
                    "visibility": "public",
                    "made_for_kids": "no",
                    "studio_url": f"{studio_server.base_url}/studio?hl=en",
                    "yes": True,
                },
                provider=FakeYouTubeProvider(),
                config=cfg,
                headless=True,
                no_dashboard=True,
            )
        )
    assert mock_confirm.called
    assert res.success is False
    assert "cancelled" in res.message.lower()


@pytest.mark.parametrize(
    "endpoint,expected_substr",
    [
        ("/studio/limit", "daily upload limit"),
        ("/studio/verify", "verification"),
        ("/studio/policy", "policy or copyright"),
        ("/studio/fail", "upload failed"),
        ("/captcha", "captcha"),
    ],
)
def test_stop_conditions_halt_queue_cleanly(
    studio_server: LocalTestServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    expected_substr: str,
) -> None:
    """Daily limit, verification needed, policy/copyright block, and 2x Upload failed stop the whole queue."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()
    studio_server.reset_mock_form()

    vid_dir = tmp_path / "stop_vids"
    _make_dummy_videos(vid_dir, ["v1.mp4", "v2.mp4"])
    add_allowed_root(str(vid_dir))

    res = asyncio.run(
        run_recipe(
            YouTubeUploadRecipe(),
            {
                "folder": str(vid_dir),
                "made_for_kids": "no",
                "studio_url": f"{studio_server.base_url}{endpoint}?hl=en",
                "yes": True,
                "backoff_base_s": 0.0,
            },
            provider=FakeYouTubeProvider(),
            config=cfg,
            headless=True,
            no_dashboard=True,
        )
    )
    assert res.success is False
    assert res.outputs["status"] == "stopped"
    assert expected_substr in (res.outputs.get("stop_reason") or "").lower()
    # Second video stayed pending when queue halted cleanly on video 1
    q = load_queue(res.outputs["queue_id"])
    assert q.jobs[1].status == "pending"


def test_crash_at_video_2_and_resume_does_not_reupload_video_1(
    studio_server: LocalTestServer, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulating crash on video 2 lets queue resume complete videos 2 & 3 without repeating video 1."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    cfg = load_config()
    studio_server.reset_mock_form()

    vid_dir = tmp_path / "resume_vids"
    _make_dummy_videos(vid_dir, ["v1.mp4", "v2.mp4", "v3.mp4"])
    add_allowed_root(str(vid_dir))

    from spark_cli.recipes import youtube_upload as yt_mod

    orig_upload = yt_mod.upload_single_video_in_studio
    calls: list[str] = []

    class CrashAtSecond(BaseException):
        pass

    async def flaky_once(job, queue, **kwargs):
        calls.append(job.id)
        if job.id == "job_002":
            raise CrashAtSecond("Simulated crash at video 2")
        return await orig_upload(job, queue, **kwargs)

    with patch.object(yt_mod, "upload_single_video_in_studio", side_effect=flaky_once):
        with pytest.raises(CrashAtSecond):
            asyncio.run(
                run_recipe(
                    YouTubeUploadRecipe(),
                    {
                        "folder": str(vid_dir),
                        "made_for_kids": "no",
                        "studio_url": f"{studio_server.base_url}/studio?hl=en",
                        "yes": True,
                        "queue_id": "yt_resume_case",
                        "backoff_base_s": 0.0,
                    },
                    provider=FakeYouTubeProvider(),
                    config=cfg,
                    headless=True,
                    no_dashboard=True,
                )
            )

    mid_q = load_queue("yt_resume_case")
    assert mid_q.jobs[0].status == "done"
    assert mid_q.jobs[1].status == "running"
    assert mid_q.jobs[2].status == "pending"
    assert calls == ["job_001", "job_002"]
    assert len(studio_server._server._mock_studio_videos) == 1  # type: ignore[union-attr]

    # Resume executes video 2 and video 3 only (total 3 uploaded in Studio, never 4)
    resumed_q = asyncio.run(
        _run_youtube_upload_queue(
            "yt_resume_case",
            config=cfg,
            headless=True,
            no_dashboard=True,
        )
    )
    assert resumed_q.status == "completed"
    assert all(j.status == "done" for j in resumed_q.jobs)
    assert [v["title"] for v in studio_server._server._mock_studio_videos] == ["v1", "v2", "v3"]  # type: ignore[union-attr]

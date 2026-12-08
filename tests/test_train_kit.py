"""Tests for Stage 9B: LoRA training kit, Colab notebook JSON, bundle packager, and offline dry-run."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import zipfile

import pytest
from typer.testing import CliRunner

from spark_cli.config import ensure_spark_home, get_spark_home
from spark_cli.main import app
from spark_cli.train.bundle import dry_run_training_bundle, pack_training_bundle
from spark_cli.train.dataset import build_dataset
from spark_cli.train.kit.export_gguf import render_ollama_modelfile
from spark_cli.train.kit.notebook import build_colab_notebook, get_default_notebook_path
from spark_cli.train.kit.train_lora import (
    DEFAULT_BASE_MODEL,
    DEFAULT_TARGET_MODULES,
    LoraTrainingConfig,
    resolve_base_model,
)

cli_runner = CliRunner()


def _setup_spark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("SPARK_HOME", str(tmp_path / ".spark"))
    monkeypatch.setenv("SPARK_NON_INTERACTIVE", "1")
    ensure_spark_home()
    return get_spark_home()


def test_lora_config_defaults_and_modelfile() -> None:
    """Verify Qwen2.5 defaults, 4-bit QLoRA T4 hyperparameters, and Ollama Modelfile template."""
    cfg = LoraTrainingConfig()
    assert cfg.base_model == DEFAULT_BASE_MODEL == "Qwen/Qwen2.5-3B-Instruct"
    assert resolve_base_model("1.5B") == "Qwen/Qwen2.5-1.5B-Instruct"
    assert resolve_base_model("3B") == "Qwen/Qwen2.5-3B-Instruct"
    assert resolve_base_model("7B") == "Qwen/Qwen2.5-7B-Instruct"
    assert cfg.lora_r == 16
    assert cfg.lora_alpha == 32
    assert cfg.lora_dropout == pytest.approx(0.05)
    assert set(["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]) == set(
        cfg.target_modules
    )
    assert set(DEFAULT_TARGET_MODULES) == set(cfg.target_modules)
    assert cfg.learning_rate == pytest.approx(2e-4)
    assert 1 <= cfg.num_train_epochs <= 3
    assert cfg.max_seq_length == 4096
    assert cfg.gradient_checkpointing is True
    assert cfg.load_in_4bit is True
    assert cfg.assistant_only_loss is True

    modelfile = render_ollama_modelfile("spark-tuned-q4_k_m.gguf")
    assert "FROM spark-tuned-q4_k_m.gguf" in modelfile
    assert "<|im_start|>" in modelfile
    assert "<|im_end|>" in modelfile
    assert "PARAMETER num_ctx 4096" in modelfile


def test_colab_notebook_valid_json_and_gpu_check(tmp_path: Path) -> None:
    """Notebook must be valid nbformat v4 JSON and halt clearly if no CUDA GPU is present."""
    nb_path = get_default_notebook_path()
    assert nb_path.exists()
    raw = json.loads(nb_path.read_text(encoding="utf-8"))
    assert raw["nbformat"] == 4
    assert isinstance(raw["cells"], list) and len(raw["cells"]) >= 7

    joined_src = "\n".join("".join(c.get("source", [])) for c in raw["cells"])
    assert "torch.cuda.is_available()" in joined_src
    assert "No GPU detected" in joined_src
    assert "train_lora.py" in joined_src
    assert "export_gguf.py" in joined_src
    assert "Q4_K_M" in joined_src
    assert "ollama create spark-tuned" in joined_src

    gen_copy = build_colab_notebook(tmp_path / "copy.ipynb")
    assert gen_copy.exists()
    assert json.loads(gen_copy.read_text(encoding="utf-8"))["nbformat"] == 4


def test_pack_bundle_dry_run_and_git_ignores(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify `spark train pack` zip contents in SPARK_HOME/train, fast schema dry-run, and zero tracked weight/dataset files."""
    spark_home = _setup_spark(tmp_path, monkeypatch)
    data_dir = spark_home / "dataset" / "export"
    build_dataset(out_dir=data_dir, max_examples=40, synth_count=40, content_count=8)

    pack_res = pack_training_bundle(dataset_dir=data_dir)
    zip_path = Path(pack_res["zip_path"])
    assert zip_path.exists()
    assert zip_path.parent == (spark_home / "train").resolve()

    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert {
            "train.jsonl",
            "val.jsonl",
            "content_train.jsonl",
            "content_val.jsonl",
            "dataset_card.md",
            "train_lora.py",
            "export_gguf.py",
            "requirements.txt",
            "colab_train.ipynb",
        } <= names

    # CLI pack + dry-run
    cli_pack = cli_runner.invoke(app, ["train", "pack", "--dataset-dir", str(data_dir)])
    assert cli_pack.exit_code == 0, cli_pack.output
    clean_pack = re.sub(r"\x1b\[[0-9;]*m", "", cli_pack.output)
    assert "Colab" in clean_pack and "spark models import-gguf" in clean_pack

    dry_res = dry_run_training_bundle(dataset_dir=data_dir, base_model="3B", sample_limit=20)
    assert dry_res["schema_valid"] is True
    assert dry_res["samples_checked"] == 20
    assert dry_res["base_model"] == "Qwen/Qwen2.5-3B-Instruct"

    cli_dry = cli_runner.invoke(app, ["train", "dry-run", "--dataset-dir", str(data_dir)])
    assert cli_dry.exit_code == 0, cli_dry.output
    assert "Schema Valid:" in re.sub(r"\x1b\[[0-9;]*m", "", cli_dry.output)

    # Verify zero dataset JSONLs / GGUF / safetensors / checkpoints tracked in git
    repo_root = Path(__file__).resolve().parent.parent
    ls_out = subprocess.check_output(["git", "ls-files"], cwd=str(repo_root), text=True)
    for tracked in ls_out.splitlines():
        assert not tracked.endswith((".gguf", ".safetensors", ".jsonl")), f"Tracked weight/dataset file: {tracked}"

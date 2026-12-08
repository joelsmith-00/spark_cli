"""Training bundle packager (`spark train pack`) and low-RAM local dry-run validator (`spark train dry-run`)."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import tempfile
from typing import Any, Optional
import zipfile

from spark_cli.config import SparkConfig, ensure_spark_home, get_spark_home, load_config
from spark_cli.train.dataset import _default_export_dir, audit_dataset, build_dataset
from spark_cli.train.kit.notebook import build_colab_notebook, get_default_notebook_path
from spark_cli.train.kit.train_lora import DEFAULT_BASE_MODEL, resolve_base_model
from spark_cli.train.synth import generate_synthetic_episodes


def pack_training_bundle(
    *,
    dataset_dir: Optional[str | Path] = None,
    out_zip: Optional[str | Path] = None,
    rebuild: bool = False,
    config: Optional[SparkConfig] = None,
) -> dict[str, Any]:
    """Assemble dataset JSONLs, dataset_card.md, LoRA scripts, requirements, and Colab notebook into ~/.spark/train/."""
    ensure_spark_home()
    cfg = config or load_config()
    src_data = Path(dataset_dir).expanduser().resolve() if dataset_dir else _default_export_dir()

    required_data = ("train.jsonl", "val.jsonl", "dataset_card.md")
    if rebuild or not all((src_data / name).exists() for name in required_data):
        build_dataset(out_dir=src_data, config=cfg)

    audit = audit_dataset(src_data)
    if not audit.passed:
        raise ValueError(
            f"Refusing to pack training bundle: privacy audit failed with {len(audit.hits)} hit(s)."
        )

    kit_dir = Path(__file__).resolve().parent / "kit"
    nb_path = get_default_notebook_path()
    if not nb_path.exists():
        build_colab_notebook(nb_path)

    train_home = get_spark_home() / "train"
    train_home.mkdir(parents=True, exist_ok=True)

    if out_zip:
        zip_target = Path(out_zip).expanduser().resolve()
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        zip_target = train_home / f"spark_train_bundle_{stamp}.zip"

    kit_files = ("train_lora.py", "export_gguf.py", "requirements.txt", "colab_train.ipynb")
    data_files = ("train.jsonl", "val.jsonl", "content_train.jsonl", "content_val.jsonl", "dataset_card.md")

    included_files: list[str] = []
    with tempfile.TemporaryDirectory(prefix="spark_pack_") as tmp_stage:
        stage_root = Path(tmp_stage) / "train_bundle"
        stage_root.mkdir(parents=True, exist_ok=True)

        for fname in data_files:
            fpath = src_data / fname
            if fpath.exists():
                shutil.copy2(fpath, stage_root / fname)
                included_files.append(fname)

        for fname in kit_files:
            fpath = kit_dir / fname
            if not fpath.exists():
                raise FileNotFoundError(f"Missing kit asset: {fpath}")
            shutil.copy2(fpath, stage_root / fname)
            included_files.append(fname)

        zip_target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_target, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for item in sorted(stage_root.iterdir()):
                zf.write(item, arcname=item.name)

    return {
        "zip_path": str(zip_target),
        "dataset_dir": str(src_data),
        "files": sorted(included_files),
        "audit_records": audit.records_scanned,
        "audit_passed": audit.passed,
    }


def dry_run_training_bundle(
    *,
    dataset_dir: Optional[str | Path] = None,
    base_model: str = DEFAULT_BASE_MODEL,
    sample_limit: int = 20,
) -> dict[str, Any]:
    """Validate chat JSONL schema quickly; tokenize 20 samples ONLY if the tokenizer is already cached locally."""
    src_data = Path(dataset_dir).expanduser().resolve() if dataset_dir else _default_export_dir()
    train_jsonl = src_data / "train.jsonl"

    samples: list[dict[str, Any]] = []
    if train_jsonl.exists():
        for raw in train_jsonl.read_text(encoding="utf-8").splitlines():
            if raw.strip():
                samples.append(json.loads(raw))
                if len(samples) >= sample_limit:
                    break
        source_used = str(train_jsonl)
    else:
        samples = generate_synthetic_episodes(sample_limit, seed=42)
        source_used = "synthetic_memory"

    if not samples:
        raise ValueError("No examples available for dry-run validation.")

    for idx, row in enumerate(samples, start=1):
        msgs = row.get("messages")
        if not isinstance(msgs, list) or len(msgs) < 3:
            raise ValueError(f"Sample #{idx}: expected messages list of >=3 turns.")
        if [m.get("role") for m in msgs[:3]] != ["system", "user", "assistant"]:
            raise ValueError(f"Sample #{idx}: expected system/user/assistant roles.")
        asst = msgs[2].get("content")
        parsed = json.loads(str(asst))
        if not isinstance(parsed, dict) or "action" not in parsed:
            raise ValueError(f"Sample #{idx}: assistant turn must be a JSON object with an 'action' field.")

    resolved_model = resolve_base_model(base_model)
    tokenized_count = 0
    avg_tokens = 0.0
    max_tokens = 0
    tokenizer_cached = False

    try:
        from transformers import AutoTokenizer  # type: ignore[import-not-found]

        tok = AutoTokenizer.from_pretrained(resolved_model, local_files_only=True)
        tokenizer_cached = True
        lengths: list[int] = []
        for row in samples:
            text = tok.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
            ids = tok(text, truncation=False)["input_ids"]
            lengths.append(len(ids))
        tokenized_count = len(lengths)
        avg_tokens = round(sum(lengths) / max(1, len(lengths)), 1)
        max_tokens = max(lengths) if lengths else 0
    except Exception:
        # Offline / uncached / transformers absent -> schema-only validation cleanly without network calls
        tokenizer_cached = False

    return {
        "schema_valid": True,
        "samples_checked": len(samples),
        "source": source_used,
        "base_model": resolved_model,
        "tokenizer_cached": tokenizer_cached,
        "tokenized_count": tokenized_count,
        "avg_tokens": avg_tokens,
        "max_tokens": max_tokens,
    }

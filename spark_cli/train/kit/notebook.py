"""Generate Colab/Kaggle Jupyter notebook (`colab_train.ipynb`) in nbformat v4 schema (Stage 9B)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def get_default_notebook_path() -> Path:
    """Return path to the bundled Colab/Kaggle LoRA training notebook."""
    return Path(__file__).resolve().parent / "colab_train.ipynb"


def _code_cell(source_lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in source_lines],
    }


def _md_cell(source_lines: list[str]) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + ("\n" if not line.endswith("\n") else "") for line in source_lines],
    }


def build_colab_notebook(out_path: str | Path | None = None) -> Path:
    """Build valid nbformat v4 JSON notebook covering GPU check, deps, upload, QLoRA train/eval, merge, GGUF & download."""
    target = Path(out_path).expanduser().resolve() if out_path else get_default_notebook_path()

    cells: list[dict[str, Any]] = [
        _md_cell(
            [
                "# Spark CLI — QLoRA Fine-Tuning on Google Colab / Kaggle GPU",
                "",
                "**Privacy Reminder:** Never upload this dataset anywhere except your own private Colab/Kaggle session.",
            ]
        ),
        _code_cell(
            [
                "# 1. GPU Verification (stops cleanly on CPU runtime)",
                "import torch",
                "if not torch.cuda.is_available():",
                "    raise SystemExit('ERROR: No GPU detected. Switch Runtime > Change runtime type > T4 GPU and restart.')",
                "print('GPU detected:', torch.cuda.get_device_name(0), 'VRAM GB:', round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2))",
            ]
        ),
        _code_cell(
            [
                "# 2. Install QLoRA dependencies",
                "%pip install -q transformers peft trl bitsandbytes accelerate datasets sentencepiece protobuf huggingface_hub",
            ]
        ),
        _code_cell(
            [
                "# 3. Upload your Spark training bundle zip (or dataset.zip) from ~/.spark/train/",
                "import zipfile, pathlib",
                "try:",
                "    from google.colab import files",
                "    uploaded = files.upload()",
                "    zip_name = next(iter(uploaded.keys()))",
                "except ImportError:",
                "    zip_name = 'dataset.zip'  # Kaggle: place uploaded zip here",
                "work_dir = pathlib.Path('./spark_work')",
                "work_dir.mkdir(parents=True, exist_ok=True)",
                "with zipfile.ZipFile(zip_name, 'r') as zf:",
                "    zf.extractall(work_dir)",
                "print('Extracted files:', sorted(p.name for p in work_dir.rglob('*') if p.is_file()))",
            ]
        ),
        _code_cell(
            [
                "# 4. Configure base model (options: '1.5B', '3B', '7B') and QLoRA hyperparameters",
                "BASE_MODEL_SIZE = '3B'  # Change to '1.5B' or '7B' if desired",
                "EPOCHS = 2",
                "LORA_R = 16",
                "LORA_ALPHA = 32",
                "MAX_SEQ_LEN = 4096",
                "print('Selected base model size:', BASE_MODEL_SIZE)",
            ]
        ),
        _code_cell(
            [
                "# 5. Train 4-bit QLoRA & evaluate on validation split (assistant-only loss)",
                "import subprocess, sys",
                "cmd = [",
                "    sys.executable, str(work_dir / 'train_lora.py'),",
                "    '--train', str(work_dir / 'train.jsonl'),",
                "    '--val', str(work_dir / 'val.jsonl'),",
                "    '--base-model', BASE_MODEL_SIZE,",
                "    '--epochs', str(EPOCHS),",
                "    '--r', str(LORA_R),",
                "    '--alpha', str(LORA_ALPHA),",
                "    '--max-seq-len', str(MAX_SEQ_LEN),",
                "    '--out', str(work_dir / 'lora_out'),",
                "]",
                "subprocess.run(cmd, check=True)",
            ]
        ),
        _code_cell(
            [
                "# 6. Clone & build llama.cpp, convert merged HF weights to GGUF Q4_K_M + Modelfile",
                "!git clone --depth 1 https://github.com/ggml-org/llama.cpp.git ./llama.cpp",
                "!cmake -B ./llama.cpp/build ./llama.cpp -DLLAMA_CURL=OFF && cmake --build ./llama.cpp/build --target llama-quantize -j 2",
                "!pip install -q -r ./llama.cpp/requirements.txt",
                "!python3 spark_work/export_gguf.py --model-dir spark_work/lora_out/merged --llama-cpp ./llama.cpp --out spark-tuned-q4_k_m.gguf --quant Q4_K_M",
            ]
        ),
        _code_cell(
            [
                "# 7. Download quantized GGUF and Modelfile for Ollama",
                "import zipfile",
                "with zipfile.ZipFile('spark-tuned-gguf.zip', 'w', compression=zipfile.ZIP_DEFLATED) as zf:",
                "    zf.write('spark-tuned-q4_k_m.gguf')",
                "    zf.write('Modelfile')",
                "try:",
                "    from google.colab import files",
                "    files.download('spark-tuned-gguf.zip')",
                "except ImportError:",
                "    print('Download spark-tuned-gguf.zip from Kaggle output files, then run: ollama create spark-tuned -f Modelfile')",
            ]
        ),
    ]

    notebook: dict[str, Any] = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.11",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }

    try:
        import nbformat  # type: ignore[import-not-found]

        nb_obj = nbformat.from_dict(notebook)
        nbformat.validate(nb_obj)
        serialized = nbformat.writes(nb_obj)
    except ImportError:
        serialized = json.dumps(notebook, indent=2) + "\n"

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(serialized, encoding="utf-8")
    return target

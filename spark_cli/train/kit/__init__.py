"""Colab/Kaggle LoRA fine-tuning, GGUF conversion, and Ollama packaging kit (Stage 9B)."""

from spark_cli.train.kit.export_gguf import export_to_gguf, render_ollama_modelfile
from spark_cli.train.kit.notebook import build_colab_notebook, get_default_notebook_path
from spark_cli.train.kit.train_lora import (
    BASE_MODEL_ALIASES,
    DEFAULT_BASE_MODEL,
    DEFAULT_TARGET_MODULES,
    LoraTrainingConfig,
    resolve_base_model,
)

__all__ = [
    "BASE_MODEL_ALIASES",
    "DEFAULT_BASE_MODEL",
    "DEFAULT_TARGET_MODULES",
    "LoraTrainingConfig",
    "build_colab_notebook",
    "export_to_gguf",
    "get_default_notebook_path",
    "render_ollama_modelfile",
    "resolve_base_model",
]

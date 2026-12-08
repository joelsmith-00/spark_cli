"""Local dataset building, synthetic episode oracle, Colab LoRA training kit, and evaluation (Stage 9)."""

from spark_cli.train.bundle import dry_run_training_bundle, pack_training_bundle
from spark_cli.train.dataset import (
    DENIED_PRIVATE_SOURCES,
    audit_dataset,
    build_dataset,
    exclude_run_from_dataset,
    get_dataset_stats,
    include_run_in_dataset,
    list_included_runs,
)
from spark_cli.train.synth import generate_synthetic_content_examples, generate_synthetic_episodes

__all__ = [
    "DENIED_PRIVATE_SOURCES",
    "audit_dataset",
    "build_dataset",
    "dry_run_training_bundle",
    "exclude_run_from_dataset",
    "generate_synthetic_content_examples",
    "generate_synthetic_episodes",
    "get_dataset_stats",
    "include_run_in_dataset",
    "list_included_runs",
    "pack_training_bundle",
]

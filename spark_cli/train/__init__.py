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
from spark_cli.train.eval import (
    EvalProviderProxy,
    EvalReport,
    EvalTaskResult,
    compare_eval_reports,
    import_gguf_to_ollama,
    load_latest_eval_report,
    run_eval,
    switch_model_with_guard,
)
from spark_cli.train.synth import generate_synthetic_content_examples, generate_synthetic_episodes

__all__ = [
    "DENIED_PRIVATE_SOURCES",
    "EvalProviderProxy",
    "EvalReport",
    "EvalTaskResult",
    "audit_dataset",
    "build_dataset",
    "compare_eval_reports",
    "dry_run_training_bundle",
    "exclude_run_from_dataset",
    "generate_synthetic_content_examples",
    "generate_synthetic_episodes",
    "get_dataset_stats",
    "import_gguf_to_ollama",
    "include_run_in_dataset",
    "list_included_runs",
    "load_latest_eval_report",
    "pack_training_bundle",
    "run_eval",
    "switch_model_with_guard",
]

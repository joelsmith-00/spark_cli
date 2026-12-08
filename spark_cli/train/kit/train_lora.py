"""Standalone QLoRA fine-tuning script for Qwen2.5-Instruct on Colab/Kaggle T4 GPUs (Stage 9B).

Run inside Google Colab or Kaggle (never on low-RAM CPU hosts):
    python train_lora.py --train train.jsonl --val val.jsonl --base-model 3B --out ./spark-lora-out
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-3B-Instruct"

BASE_MODEL_ALIASES: dict[str, str] = {
    "1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "3b": "Qwen/Qwen2.5-3B-Instruct",
    "7b": "Qwen/Qwen2.5-7B-Instruct",
}

DEFAULT_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def resolve_base_model(model_or_alias: str) -> str:
    """Resolve size aliases ('1.5B', '3B', '7B') to canonical Qwen2.5-Instruct repo IDs."""
    clean = (model_or_alias or "").strip()
    if not clean:
        return DEFAULT_BASE_MODEL
    return BASE_MODEL_ALIASES.get(clean.lower(), clean)


@dataclass
class LoraTrainingConfig:
    """4-bit QLoRA hyperparameters tuned for a free 15 GB T4 GPU."""

    base_model: str = DEFAULT_BASE_MODEL
    train_file: str = "train.jsonl"
    val_file: str = "val.jsonl"
    output_dir: str = "./outputs/spark-lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(default_factory=lambda: list(DEFAULT_TARGET_MODULES))
    learning_rate: float = 2e-4
    num_train_epochs: int = 2
    max_seq_length: int = 4096
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 8
    warmup_ratio: float = 0.05
    gradient_checkpointing: bool = True
    load_in_4bit: bool = True
    assistant_only_loss: bool = True
    use_unsloth: bool = False
    save_merged: bool = True
    seed: int = 42


def load_chat_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Read chat-format JSONL (`messages: [{role, content}, ...]`) cleanly."""
    rows: list[dict[str, Any]] = []
    for raw in Path(path).read_text(encoding="utf-8").splitlines():
        if raw.strip():
            obj = json.loads(raw)
            if isinstance(obj.get("messages"), list):
                rows.append({"messages": obj["messages"]})
    return rows


def run_lora_training(cfg: LoraTrainingConfig) -> dict[str, Any]:
    """Execute 4-bit QLoRA SFT training on GPU, compute loss strictly on assistant tokens, and save adapter + merged weights."""
    import torch  # type: ignore[import-not-found]
    from datasets import Dataset  # type: ignore[import-not-found]
    from peft import LoraConfig, prepare_model_for_kbit_training  # type: ignore[import-not-found]
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # type: ignore[import-not-found]
    from trl import DataCollatorForCompletionOnlyLM, SFTConfig, SFTTrainer  # type: ignore[import-not-found]

    if not torch.cuda.is_available():
        raise RuntimeError(
            "No CUDA GPU detected. Stop: run QLoRA training on a GPU runtime (Colab T4 / Kaggle GPU), never CPU."
        )

    out_dir = Path(cfg.output_dir)
    adapter_dir = out_dir / "adapter"
    merged_dir = out_dir / "merged"
    adapter_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_chat_jsonl(cfg.train_file)
    val_rows = load_chat_jsonl(cfg.val_file) if Path(cfg.val_file).exists() else []
    train_ds = Dataset.from_list(train_rows)
    val_ds = Dataset.from_list(val_rows) if val_rows else None

    use_bf16 = torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if use_bf16 else torch.float16

    model = None
    tokenizer = None
    using_unsloth = False

    if cfg.use_unsloth:
        try:
            from unsloth import FastLanguageModel  # type: ignore[import-not-found]

            model, tokenizer = FastLanguageModel.from_pretrained(
                model_name=cfg.base_model,
                max_seq_length=cfg.max_seq_length,
                dtype=None,
                load_in_4bit=cfg.load_in_4bit,
            )
            model = FastLanguageModel.get_peft_model(
                model,
                r=cfg.lora_r,
                lora_alpha=cfg.lora_alpha,
                lora_dropout=cfg.lora_dropout,
                target_modules=cfg.target_modules,
                use_gradient_checkpointing="unsloth",
                random_state=cfg.seed,
            )
            using_unsloth = True
        except ImportError:
            using_unsloth = False

    if not using_unsloth:
        tokenizer = AutoTokenizer.from_pretrained(cfg.base_model, use_fast=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=cfg.load_in_4bit,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            cfg.base_model,
            quantization_config=bnb_cfg,
            device_map="auto",
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg.gradient_checkpointing)
        peft_cfg = LoraConfig(
            r=cfg.lora_r,
            lora_alpha=cfg.lora_alpha,
            lora_dropout=cfg.lora_dropout,
            target_modules=cfg.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
        )
    else:
        peft_cfg = None

    def _format_chat(example: dict[str, Any]) -> list[str]:
        texts = []
        for msgs in example["messages"]:
            texts.append(tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False))
        return texts

    # Mask loss strictly to assistant completion tokens (`<|im_start|>assistant\n` for Qwen2.5)
    response_template = "<|im_start|>assistant\n"
    collator = DataCollatorForCompletionOnlyLM(
        response_template=response_template,
        tokenizer=tokenizer,
    ) if cfg.assistant_only_loss else None

    sft_args = SFTConfig(
        output_dir=str(out_dir / "checkpoints"),
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        gradient_accumulation_steps=cfg.gradient_accumulation_steps,
        learning_rate=cfg.learning_rate,
        num_train_epochs=cfg.num_train_epochs,
        max_seq_length=cfg.max_seq_length,
        warmup_ratio=cfg.warmup_ratio,
        lr_scheduler_type="cosine",
        logging_steps=10,
        eval_strategy="epoch" if val_ds is not None else "no",
        save_strategy="epoch",
        fp16=not use_bf16,
        bf16=use_bf16,
        gradient_checkpointing=cfg.gradient_checkpointing,
        optim="paged_adamw_8bit",
        seed=cfg.seed,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        peft_config=peft_cfg,
        formatting_func=_format_chat,
        data_collator=collator,
        args=sft_args,
    )
    train_metrics = trainer.train()
    eval_metrics = trainer.evaluate() if val_ds is not None else {}

    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    if cfg.save_merged:
        merged_dir.mkdir(parents=True, exist_ok=True)
        if using_unsloth:
            trainer.model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")
        else:
            merged_model = trainer.model.merge_and_unload()
            merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
            tokenizer.save_pretrained(str(merged_dir))

    summary = {
        "config": asdict(cfg),
        "used_unsloth": using_unsloth,
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "train_loss": float(getattr(train_metrics, "training_loss", 0.0)),
        "eval_metrics": dict(eval_metrics),
        "adapter_dir": str(adapter_dir),
        "merged_dir": str(merged_dir) if cfg.save_merged else "",
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Spark LoRA training script (Colab/Kaggle T4 GPU).")
    parser.add_argument("--train", default="train.jsonl", help="Path to train.jsonl")
    parser.add_argument("--val", default="val.jsonl", help="Path to val.jsonl")
    parser.add_argument("--base-model", default="3B", help="Base model ID or alias: 1.5B, 3B (default), 7B")
    parser.add_argument("--out", default="./outputs/spark-lora", help="Output directory for adapter & merged weights")
    parser.add_argument("--epochs", type=int, default=2, help="Epochs (1-3 recommended)")
    parser.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    parser.add_argument("--r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Max sequence length")
    parser.add_argument("--use-unsloth", action="store_true", help="Enable Unsloth acceleration when installed")
    args = parser.parse_args()

    cfg = LoraTrainingConfig(
        base_model=resolve_base_model(args.base_model),
        train_file=args.train,
        val_file=args.val,
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lora_r=args.r,
        lora_alpha=args.alpha,
        max_seq_length=args.max_seq_len,
        use_unsloth=args.use_unsloth,
    )
    summary = run_lora_training(cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

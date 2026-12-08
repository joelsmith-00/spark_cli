"""Merge LoRA weights, convert HuggingFace model to quantized Q4_K_M GGUF, and generate Ollama Modelfile (Stage 9B)."""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess
from typing import Optional

_QWEN_OLLAMA_TEMPLATE = '''FROM {gguf_filename}

TEMPLATE """{{{{- if .System }}}}<|im_start|>system
{{{{ .System }}}}<|im_end|>
{{{{- end }}}}{{{{- range .Messages }}}}
<|im_start|>{{{{ .Role }}}}
{{{{ .Content }}}}<|im_end|>
{{{{- end }}}}<|im_start|>assistant
"""

PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
PARAMETER stop "<|im_start|>"
PARAMETER stop "<|im_end|>"
PARAMETER stop "<|endoftext|>"

SYSTEM """You are Spark, a browser agent. Reply with ONE JSON action object per turn."""
'''


def render_ollama_modelfile(gguf_filename: str = "spark-tuned-q4_k_m.gguf") -> str:
    """Generate an Ollama Modelfile using Qwen2.5 chat template and Spark sampling defaults."""
    return _QWEN_OLLAMA_TEMPLATE.format(gguf_filename=gguf_filename)


def export_to_gguf(
    model_dir: str | Path,
    *,
    out_gguf: str | Path = "./outputs/spark-tuned-q4_k_m.gguf",
    llama_cpp_dir: str | Path = "./llama.cpp",
    quant_type: str = "Q4_K_M",
    adapter_dir: Optional[str | Path] = None,
) -> Path:
    """Optionally merge LoRA adapter, convert HF weights via llama.cpp, quantize to Q4_K_M, and write Modelfile."""
    src_dir = Path(model_dir).expanduser().resolve()
    gguf_out = Path(out_gguf).expanduser().resolve()
    gguf_out.parent.mkdir(parents=True, exist_ok=True)

    if adapter_dir:
        import torch  # type: ignore[import-not-found]
        from peft import PeftModel  # type: ignore[import-not-found]
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore[import-not-found]

        merged_dir = gguf_out.parent / "merged_hf"
        merged_dir.mkdir(parents=True, exist_ok=True)
        base = AutoModelForCausalLM.from_pretrained(str(src_dir), torch_dtype=torch.float16, device_map="cpu")
        tok = AutoTokenizer.from_pretrained(str(src_dir))
        peft_model = PeftModel.from_pretrained(base, str(Path(adapter_dir).expanduser().resolve()))
        merged = peft_model.merge_and_unload()
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        src_dir = merged_dir

    cpp_dir = Path(llama_cpp_dir).expanduser().resolve()
    convert_script = cpp_dir / "convert_hf_to_gguf.py"
    if not convert_script.exists():
        raise FileNotFoundError(
            f"llama.cpp convert_hf_to_gguf.py not found at '{convert_script}'. "
            "Clone llama.cpp or use Colab notebook cell to build it."
        )

    f16_gguf = gguf_out.with_name(gguf_out.stem + "-f16.gguf")
    subprocess.run(
        ["python3", str(convert_script), str(src_dir), "--outfile", str(f16_gguf), "--outtype", "f16"],
        check=True,
    )

    quant_bin = shutil.which("llama-quantize") or str(cpp_dir / "build" / "bin" / "llama-quantize")
    if Path(quant_bin).exists() or shutil.which(quant_bin):
        subprocess.run([quant_bin, str(f16_gguf), str(gguf_out), quant_type], check=True)
    else:
        raise FileNotFoundError("llama-quantize binary not found; build llama.cpp before quantizing.")

    modelfile_path = gguf_out.parent / "Modelfile"
    modelfile_path.write_text(render_ollama_modelfile(gguf_out.name), encoding="utf-8")
    return gguf_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert merged HF model to Q4_K_M GGUF + Ollama Modelfile.")
    parser.add_argument("--model-dir", required=True, help="Merged HuggingFace model directory (or base model with --adapter)")
    parser.add_argument("--adapter", default=None, help="Optional LoRA adapter directory to merge first")
    parser.add_argument("--out", default="./outputs/spark-tuned-q4_k_m.gguf", help="Output quantized GGUF path")
    parser.add_argument("--llama-cpp", default="./llama.cpp", help="Path to llama.cpp checkout")
    parser.add_argument("--quant", default="Q4_K_M", help="GGUF quantization type (default Q4_K_M)")
    args = parser.parse_args()

    out = export_to_gguf(
        args.model_dir,
        out_gguf=args.out,
        llama_cpp_dir=args.llama_cpp,
        quant_type=args.quant,
        adapter_dir=args.adapter,
    )
    print(f"Exported GGUF: {out}\nNext step locally: ollama create spark-tuned -f {out.parent / 'Modelfile'}")


if __name__ == "__main__":
    main()

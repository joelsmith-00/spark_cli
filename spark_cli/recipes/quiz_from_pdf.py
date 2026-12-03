"""Built-in `quiz-from-pdf` recipe: allowlist check -> Stage 2 ingest -> grounded quiz -> Google Form."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from rich.console import Console

from spark_cli.browser.session import BrowserSession
from spark_cli.config import SparkConfig
from spark_cli.providers.base import BaseProvider
from spark_cli.rag.chunker import chunk_text
from spark_cli.rag.loader import extract_text_from_file, ingest_path
from spark_cli.rag.retriever import retrieve
from spark_cli.rag.store import RAGStore
from spark_cli.recipes.base import Recipe, RecipeInput, RecipeResult
from spark_cli.recipes.forms.builder import DEFAULT_FORMS_HOME_URL
from spark_cli.recipes.forms.generator import generate_form_spec
from spark_cli.recipes.forms.google_form import GoogleFormRecipe
from spark_cli.safety.paths import check_path
from spark_cli.safety.secrets import redact_secrets

QUIZ_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".pdf", ".docx", ".txt", ".md"})


def prepare_quiz_source_chunks(
    file_path: str | Path,
    *,
    topic: str = "",
    provider: Optional[BaseProvider] = None,
    store: Optional[RAGStore] = None,
    max_chunks: int = 6,
) -> tuple[Path, str]:
    """Validate path against Stage 6 allowlist, ingest with Stage 2 loader, and select chunks."""
    # Stage 6 path allowlist check (raises PermissionError with `spark access add <folder>`)
    allowed_path = check_path(file_path, mode="read")
    if not allowed_path.exists() or not allowed_path.is_file():
        raise FileNotFoundError(f"Source document not found: {allowed_path}")

    ext = allowed_path.suffix.lower()
    if ext not in QUIZ_SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported document extension '{ext}'. Supported: {', '.join(sorted(QUIZ_SUPPORTED_EXTENSIONS))}"
        )

    rag_store = store or RAGStore()
    col_hash = hashlib.sha256(str(allowed_path).encode("utf-8")).hexdigest()[:10]
    collection_name = f"quiz_src_{col_hash}"

    ingest_path(
        allowed_path,
        store=rag_store,
        provider=provider,
        collection_name=collection_name,
    )

    query_text = (topic or "").strip() or f"key concepts facts definitions from {allowed_path.stem}"
    hits = retrieve(
        query_text,
        collections=collection_name,
        k=max_chunks,
        store=rag_store,
        provider=provider,
    )

    selected_parts = [str(h.get("text") or "").strip() for h in hits if str(h.get("text") or "").strip()]
    if not selected_parts:
        raw_text = extract_text_from_file(allowed_path)
        selected_parts = [c.text for c in chunk_text(raw_text)[:max_chunks]]

    joined = redact_secrets("\n\n---\n\n".join(selected_parts)).strip()
    if not joined:
        raise ValueError(f"No readable text extracted from '{allowed_path.name}'.")
    return allowed_path, joined


class QuizFromPdfRecipe(Recipe):
    """Generate a Google Forms quiz strictly grounded in an allowlisted PDF/DOCX/TXT file."""

    name = "quiz-from-pdf"
    description = "Ingest notes (.pdf/.docx/.txt) via allowlist + Stage 2 RAG and build a quiz in Google Forms."
    keywords = [
        "quiz from pdf",
        "pdf quiz",
        "quiz from file",
        "quiz from notes",
        "docx quiz",
        "notes quiz",
    ]
    inputs = [
        RecipeInput(
            name="file",
            type="path",
            description="Path to .pdf, .docx, .txt, or .md notes (must be allowlisted)",
            required=True,
        ),
        RecipeInput(
            name="topic",
            type="str",
            description="Optional focus topic inside the notes",
            default="",
            required=False,
        ),
        RecipeInput(
            name="questions",
            type="int",
            description="Number of quiz questions (1-30)",
            default=5,
            required=False,
        ),
        RecipeInput(
            name="type",
            type="str",
            description="Question type (default mcq)",
            default="mcq",
            required=False,
        ),
        RecipeInput(
            name="email",
            type="bool",
            description="Collect responder email addresses",
            default=False,
            required=False,
        ),
        RecipeInput(
            name="copy",
            type="bool",
            description="Copy share link to clipboard when finished",
            default=False,
            required=False,
        ),
    ]
    source = "builtin"

    def __init__(self) -> None:
        self._delegate = GoogleFormRecipe()

    def step_names(self, spec: Optional[dict[str, Any]] = None) -> list[str]:
        return self._delegate.step_names(spec)

    def resolve_inputs(self, raw_inputs: dict[str, Any]) -> dict[str, Any]:
        resolved = super().resolve_inputs(raw_inputs)
        for passthrough in ("forms_url", "yes", "rag_store"):
            if passthrough in raw_inputs and raw_inputs[passthrough] is not None:
                resolved[passthrough] = raw_inputs[passthrough]
        return resolved

    async def generate(
        self,
        inputs: dict[str, Any],
        provider: BaseProvider,
    ) -> dict[str, Any]:
        """Verify path allowlist, ingest document chunks, and generate quiz questions ONLY from source text."""
        allowed_path, source_chunks = prepare_quiz_source_chunks(
            inputs["file"],
            topic=str(inputs.get("topic") or ""),
            provider=provider,
            store=inputs.get("rag_store"),
        )
        effective_topic = (
            str(inputs.get("topic") or "").strip()
            or f"Quiz on {allowed_path.stem.replace('_', ' ').replace('-', ' ')}"
        )

        form_spec = await generate_form_spec(
            effective_topic,
            provider=provider,
            num_questions=int(inputs.get("questions") or 5),
            question_type=str(inputs.get("type") or "mcq"),
            quiz_mode=True,
            collect_email=bool(inputs.get("email", False)),
            source_text=source_chunks,
        )
        return {
            "form_spec": form_spec.model_dump(),
            "source_file": str(allowed_path),
            "source_text_preview": source_chunks[:400],
            "url": str(inputs.get("forms_url") or DEFAULT_FORMS_HOME_URL),
            "copy": bool(inputs.get("copy", False)),
            "yes": bool(inputs.get("yes", True)),
        }

    async def execute(
        self,
        spec: dict[str, Any],
        session: BrowserSession,
        ui: Console,
        *,
        provider: Optional[BaseProvider] = None,
        config: Optional[SparkConfig] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> RecipeResult:
        """Build the generated quiz FormSpec via GoogleFormRecipe."""
        res = await self._delegate.execute(
            spec,
            session,
            ui,
            provider=provider,
            config=config,
            context=context,
        )
        res.recipe_name = self.name
        if spec.get("source_file"):
            res.outputs["source_file"] = spec["source_file"]
        return res

"""Unit tests for Spark RAG system: chunker, document loader, store, and retriever."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
import pytest

from spark_cli.providers.base import BaseProvider
from spark_cli.rag.chunker import chunk_text
from spark_cli.rag.loader import extract_text_from_file, ingest_path
from spark_cli.rag.retriever import retrieve
from spark_cli.rag.store import RAGStore


class FakeEmbeddingProvider(BaseProvider):
    """Deterministic mock embedding provider for tests without requiring Ollama."""

    @property
    def name(self) -> str:
        return "fake-embedder"

    @property
    def supports_vision(self) -> bool:
        return False

    def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: Optional[dict[str, Any]] = None,
    ) -> str:
        return "Fake LLM answer based on context."

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Generate deterministic 8-dimensional float vectors."""
        embeddings: list[list[float]] = []
        for text in texts:
            vec = [0.0] * 8
            lowered = text.lower()
            if "install" in lowered or "setup" in lowered:
                vec[0] = 1.0
            if "browser" in lowered or "playwright" in lowered:
                vec[1] = 1.0
            if "recipe" in lowered or "cooking" in lowered:
                vec[2] = 1.0
            if sum(vec) == 0:
                vec[7] = 1.0
            embeddings.append(vec)
        return embeddings


# ============================================================================
# 1. Chunker Tests
# ============================================================================


def test_chunk_text_empty() -> None:
    """Verify empty or whitespace strings return an empty list of chunks."""
    assert chunk_text("") == []
    assert chunk_text("   \n\t  ") == []


def test_chunk_text_single_short() -> None:
    """Verify short text produces exactly one chunk with correct metadata."""
    sample = "Spark CLI is an autonomous browser agent running locally."
    chunks = chunk_text(sample, chunk_size_tokens=100, overlap_tokens=10)
    assert len(chunks) == 1
    assert chunks[0].text == sample
    assert chunks[0].chunk_index == 0
    assert chunks[0].total_chunks == 1


def test_chunk_text_overlapping() -> None:
    """Verify long text produces multiple overlapping chunks."""
    # Generate 100 distinct words
    words = [f"word{i}" for i in range(100)]
    text = " ".join(words)

    # 40 words per chunk, 10 words overlap -> step of 30 words
    chunks = chunk_text(text, chunk_size_tokens=53, overlap_tokens=13)
    assert len(chunks) > 1
    assert chunks[0].chunk_index == 0
    assert chunks[0].total_chunks == len(chunks)

    # Check that chunk 1 contains words that overlap with chunk 0
    words_chunk0 = set(chunks[0].text.split())
    words_chunk1 = set(chunks[1].text.split())
    overlap = words_chunk0.intersection(words_chunk1)
    assert len(overlap) > 0


# ============================================================================
# 2. Loader & Ingestion Tests
# ============================================================================


def test_extract_text_from_file_markdown(tmp_path: Path) -> None:
    """Verify text extraction from a Markdown file."""
    md_file = tmp_path / "guide.md"
    md_file.write_text("# Spark Guide\n\nRun `./install.sh` to install.", encoding="utf-8")

    text = extract_text_from_file(md_file)
    assert "# Spark Guide" in text
    assert "./install.sh" in text


def test_extract_text_unsupported_extension(tmp_path: Path) -> None:
    """Verify ValueError is raised when encountering an unsupported file type."""
    bin_file = tmp_path / "app.exe"
    bin_file.write_bytes(b"\x00\x01\x02")

    with pytest.raises(ValueError, match="Unsupported file format"):
        extract_text_from_file(bin_file)


def test_ingest_path_and_retrieve(tmp_path: Path) -> None:
    """Verify ingesting a sample file into ChromaDB and retrieving the right chunk."""
    store = RAGStore(persist_dir=tmp_path / "rag")
    fake_provider = FakeEmbeddingProvider()

    # Create two test documents: one about installation, one about recipes
    doc_install = tmp_path / "install.md"
    doc_install.write_text(
        "To install Spark CLI, run the install script: ./install.sh.\n"
        "This creates the virtual environment and installs Playwright Chromium.",
        encoding="utf-8",
    )

    doc_recipe = tmp_path / "pancake_recipe.txt"
    doc_recipe.write_text(
        "To make pancakes, mix flour, eggs, and milk in a bowl. Cook on a skillet.",
        encoding="utf-8",
    )

    # Ingest install.md
    res1 = ingest_path(doc_install, store=store, provider=fake_provider)
    assert res1["files_ingested"] == 1
    assert res1["chunks_ingested"] >= 1

    # Ingest pancake_recipe.txt
    res2 = ingest_path(doc_recipe, store=store, provider=fake_provider)
    assert res2["files_ingested"] == 1

    # Query for installation instructions
    results = retrieve(
        query="How do I install Spark CLI?",
        collections="documents",
        k=2,
        store=store,
        provider=fake_provider,
    )

    assert len(results) >= 1
    top_result = results[0]
    assert top_result["source"] == str(doc_install)
    assert "./install.sh" in top_result["document"]
    assert top_result["score"] > 0.0


def test_rag_store_list_and_clear(tmp_path: Path) -> None:
    """Verify listing collections and clearing collection contents."""
    store = RAGStore(persist_dir=tmp_path / "rag")
    fake_provider = FakeEmbeddingProvider()

    doc = tmp_path / "sample.txt"
    doc.write_text("Sample document text for test", encoding="utf-8")
    ingest_path(doc, store=store, provider=fake_provider, collection_name="documents")

    cols = store.list_collections()
    doc_col = next((c for c in cols if c["name"] == "documents"), None)
    assert doc_col is not None
    assert doc_col["count"] > 0

    # Clear collection
    store.clear_collection("documents")
    cols_after = store.list_collections()
    doc_col_after = next((c for c in cols_after if c["name"] == "documents"), None)
    assert doc_col_after is not None
    assert doc_col_after["count"] == 0

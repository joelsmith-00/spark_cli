"""File ingestion loader for Spark RAG system.

Supports loading and extracting text from .txt, .md, .pdf, .docx, and .csv files,
chunking the content, computing embeddings, and storing them in ChromaDB.
"""

from __future__ import annotations

import csv
import hashlib
from pathlib import Path
from typing import Any, Optional

import pypdf
import docx

from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.rag.chunker import chunk_text
from spark_cli.rag.store import RAGStore

SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf", ".docx", ".csv"}


def extract_text_from_file(file_path: Path) -> str:
    """Extract plain text from a supported file type.

    Args:
        file_path: Path to the target document.

    Returns:
        Extracted text content.

    Raises:
        ValueError: If the file format is unsupported.
    """
    ext = file_path.suffix.lower()

    if ext in {".txt", ".md"}:
        try:
            return file_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            return file_path.read_text(encoding="latin-1", errors="replace")

    if ext == ".pdf":
        text_parts: list[str] = []
        reader = pypdf.PdfReader(str(file_path))
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_parts.append(extracted)
        return "\n\n".join(text_parts)

    if ext == ".docx":
        doc = docx.Document(str(file_path))
        paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    if ext == ".csv":
        rows: list[str] = []
        with open(file_path, "r", encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            for row in reader:
                if row:
                    rows.append(", ".join(row))
        return "\n".join(rows)

    raise ValueError(
        f"Unsupported file format '{ext}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
    )


def ingest_path(
    path: Path,
    store: Optional[RAGStore] = None,
    provider: Optional[BaseProvider] = None,
    collection_name: str = "documents",
) -> dict[str, Any]:
    """Ingest a single file or a directory into the RAG collection.

    Args:
        path: File or directory path to ingest.
        store: Optional RAGStore instance. Defaults to standard store.
        provider: Optional provider instance for embeddings. Defaults to active provider.
        collection_name: Target collection. Defaults to 'documents'.

    Returns:
        Summary dict containing 'files_ingested', 'chunks_ingested', and 'files'.
    """
    resolved = path.resolve()
    if not resolved.exists():
        raise FileNotFoundError(f"Path does not exist: {path}")

    rag_store = store or RAGStore()
    emb_provider = provider or get_provider()

    target_files: list[Path] = []
    if resolved.is_file():
        if resolved.suffix.lower() in SUPPORTED_EXTENSIONS:
            target_files.append(resolved)
        else:
            raise ValueError(
                f"File '{resolved.name}' has unsupported extension '{resolved.suffix}'. "
                f"Supported extensions: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
            )
    else:
        for ext in SUPPORTED_EXTENSIONS:
            target_files.extend(resolved.rglob(f"*{ext}"))

    total_chunks = 0
    ingested_files: list[str] = []

    for file_path in target_files:
        try:
            content = extract_text_from_file(file_path)
            if not content.strip():
                continue

            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "file_type": file_path.suffix.lower(),
            }

            chunks = chunk_text(content, metadata=metadata)
            if not chunks:
                continue

            chunk_texts = [c.text for c in chunks]
            embeddings = emb_provider.embed(chunk_texts)

            # Generate stable deterministic IDs based on file path and chunk index
            file_hash = hashlib.sha256(str(file_path).encode("utf-8")).hexdigest()[:12]
            ids = [f"{file_hash}_{c.chunk_index}" for c in chunks]
            metadatas = [c.metadata for c in chunks]

            rag_store.add_chunks(
                collection_name=collection_name,
                ids=ids,
                documents=chunk_texts,
                embeddings=embeddings,
                metadatas=metadatas,
            )

            total_chunks += len(chunks)
            ingested_files.append(str(file_path))

        except Exception as err:
            raise RuntimeError(f"Error ingesting file '{file_path}': {err}") from err

    return {
        "files_ingested": len(ingested_files),
        "chunks_ingested": total_chunks,
        "files": ingested_files,
    }

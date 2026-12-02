"""Text chunking module for Spark RAG system.

Splits text content into overlapping segments (default ~500 tokens with 50 tokens overlap)
suitable for embedding and semantic retrieval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TextChunk:
    """Represents a chunk of text with positional and contextual metadata."""

    text: str
    chunk_index: int
    total_chunks: int
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    chunk_size_tokens: int = 500,
    overlap_tokens: int = 50,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping chunks based on word/token approximation.

    Roughly approximates 1 token ~ 0.75 words (4 chars).
    500 tokens ~ 375 words. 50 tokens ~ 38 words.

    Args:
        text: Raw text to split.
        chunk_size_tokens: Target chunk size in tokens.
        overlap_tokens: Number of overlapping tokens between consecutive chunks.
        metadata: Base metadata dictionary to attach to each chunk.

    Returns:
        A list of TextChunk objects.
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    words = cleaned.split()
    if not words:
        return []

    # Calculate word counts from tokens
    words_per_chunk = max(10, int(chunk_size_tokens * 0.75))
    overlap_words = max(0, min(int(overlap_tokens * 0.75), words_per_chunk - 1))
    step = max(1, words_per_chunk - overlap_words)

    raw_chunks: list[str] = []
    for i in range(0, len(words), step):
        chunk_words = words[i : i + words_per_chunk]
        chunk_str = " ".join(chunk_words).strip()
        if chunk_str:
            raw_chunks.append(chunk_str)
        if i + words_per_chunk >= len(words):
            break

    base_meta = dict(metadata or {})
    total = len(raw_chunks)

    return [
        TextChunk(
            text=chunk_str,
            chunk_index=idx,
            total_chunks=total,
            metadata={
                **base_meta,
                "chunk_index": idx,
                "total_chunks": total,
            },
        )
        for idx, chunk_str in enumerate(raw_chunks)
    ]

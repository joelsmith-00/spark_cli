"""Semantic retrieval module for Spark RAG system.

Embeds search queries using the active local provider (nomic-embed-text)
and retrieves relevant chunks from one or more ChromaDB collections.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence, Union

from spark_cli.providers.base import BaseProvider
from spark_cli.providers.factory import get_provider
from spark_cli.rag.store import RAGStore


def retrieve(
    query: str,
    collections: Union[str, Sequence[str]] = "documents",
    k: int = 4,
    store: Optional[RAGStore] = None,
    provider: Optional[BaseProvider] = None,
) -> list[dict[str, Any]]:
    """Retrieve top-k semantically relevant text chunks across specified collections.

    Args:
        query: User search query or question.
        collections: Single collection name or sequence of collection names to search.
        k: Maximum number of combined top results to return.
        store: Optional RAGStore instance. Defaults to persistent ~/.spark/rag.
        provider: Optional provider for embeddings. Defaults to active provider.

    Returns:
        List of dictionaries containing document, source, score, collection, and metadata.
    """
    if not query or not query.strip():
        return []

    rag_store = store or RAGStore()
    emb_provider = provider or get_provider()

    target_collections = [collections] if isinstance(collections, str) else list(collections)

    # Generate query embedding
    query_embeddings = emb_provider.embed([query.strip()])
    if not query_embeddings:
        return []
    query_vec = query_embeddings[0]

    all_results: list[dict[str, Any]] = []
    for col_name in target_collections:
        results = rag_store.query(
            collection_name=col_name,
            query_embedding=query_vec,
            n_results=k,
        )
        for item in results:
            meta = item.get("metadata", {})
            all_results.append({
                "id": item.get("id"),
                "document": item.get("document", ""),
                "source": meta.get("source", meta.get("filename", "unknown")),
                "score": float(item.get("score", 0.0)),
                "collection": col_name,
                "metadata": meta,
            })

    # Sort combined results by similarity score descending
    all_results.sort(key=lambda x: x["score"], reverse=True)
    return all_results[:k]

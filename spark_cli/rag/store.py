"""ChromaDB persistent store management for Spark RAG system.

Maintains collections for recipes, site_memory, documents, and past_runs
at ~/.spark/rag/.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from chromadb.api.models.Collection import Collection

from spark_cli.config import get_spark_home

DEFAULT_COLLECTIONS: tuple[str, ...] = (
    "recipes",
    "site_memory",
    "documents",
    "past_runs",
)


class RAGStore:
    """Persistent ChromaDB vector database manager."""

    def __init__(self, persist_dir: Optional[Path] = None) -> None:
        """Initialize the persistent ChromaDB client.

        Args:
            persist_dir: Optional directory path. Defaults to ~/.spark/rag.
        """
        import chromadb

        self.persist_dir = persist_dir or (get_spark_home() / "rag")
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self._ensure_default_collections()

    def _ensure_default_collections(self) -> None:
        """Initialize required default collections if they do not yet exist."""
        for col_name in DEFAULT_COLLECTIONS:
            self.client.get_or_create_collection(
                name=col_name,
                metadata={"hnsw:space": "cosine"},
            )

    def get_collection(self, name: str) -> Collection:
        """Retrieve or create a collection by name.

        Args:
            name: Collection identifier.

        Returns:
            The ChromaDB Collection object.
        """
        return self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )

    def list_collections(self) -> list[dict[str, Any]]:
        """List all collections along with their record counts.

        Returns:
            List of dictionaries containing name and count.
        """
        collections_info = []
        existing = self.client.list_collections()
        for col in existing:
            collections_info.append({
                "name": col.name,
                "count": col.count(),
            })
        return sorted(collections_info, key=lambda x: x["name"])

    def add_chunks(
        self,
        collection_name: str,
        ids: list[str],
        documents: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict[str, Any]],
    ) -> int:
        """Add vectorized text chunks into a specified collection.

        Args:
            collection_name: Target collection name.
            ids: Unique IDs for each chunk.
            documents: Text contents of chunks.
            embeddings: Float embedding vectors.
            metadatas: Metadata dictionaries for each chunk.

        Returns:
            Count of chunks successfully added.
        """
        if not ids:
            return 0

        from spark_cli.safety.secrets import redact_secrets, scan_text_for_secrets

        sanitized_docs = [
            redact_secrets(d) if scan_text_for_secrets(d) else d for d in documents
        ]
        col = self.get_collection(collection_name)
        col.add(
            ids=ids,
            documents=sanitized_docs,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(ids)

    def query(
        self,
        collection_name: str,
        query_embedding: list[float],
        n_results: int = 4,
    ) -> list[dict[str, Any]]:
        """Query a collection by vector similarity.

        Args:
            collection_name: Name of collection to search.
            query_embedding: Embedding vector of the search query.
            n_results: Maximum results to return.

        Returns:
            List of result dicts with document, metadata, id, and distance/score.
        """
        col = self.get_collection(collection_name)
        if col.count() == 0:
            return []

        actual_n = min(n_results, col.count())
        res = col.query(
            query_embeddings=[query_embedding],
            n_results=actual_n,
            include=["documents", "metadatas", "distances"],
        )

        output: list[dict[str, Any]] = []
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        distances = res.get("distances", [[]])[0]
        ids = res.get("ids", [[]])[0]

        for idx, doc in enumerate(docs):
            dist = distances[idx] if idx < len(distances) else 0.0
            # Convert cosine distance to similarity score: similarity = 1.0 - distance
            score = max(0.0, 1.0 - dist)
            meta = metas[idx] if idx < len(metas) else {}
            output.append({
                "id": ids[idx] if idx < len(ids) else str(idx),
                "document": doc,
                "metadata": meta,
                "score": score,
                "distance": dist,
                "collection": collection_name,
            })

        return output

    def clear_collection(self, collection_name: str) -> None:
        """Remove all records from a collection by deleting and recreating it.

        Args:
            collection_name: Name of collection to clear.
        """
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass
        self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

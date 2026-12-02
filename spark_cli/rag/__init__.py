"""RAG system package for Spark CLI."""

from spark_cli.rag.chunker import TextChunk, chunk_text
from spark_cli.rag.loader import extract_text_from_file, ingest_path
from spark_cli.rag.retriever import retrieve
from spark_cli.rag.store import DEFAULT_COLLECTIONS, RAGStore

__all__ = [
    "DEFAULT_COLLECTIONS",
    "RAGStore",
    "TextChunk",
    "chunk_text",
    "extract_text_from_file",
    "ingest_path",
    "retrieve",
]

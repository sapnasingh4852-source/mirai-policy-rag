"""Top-level entry module exposing the required `answer(question: str) -> dict` API."""

from src.rag import answer, ensure_indexed, retrieve_chunks

__all__ = ["answer", "ensure_indexed", "retrieve_chunks"]

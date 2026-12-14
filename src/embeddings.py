"""Embedding provider factory for ChromaDB collections."""

from __future__ import annotations

from typing import Any

from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from chromadb.utils.embedding_functions import (
    ONNXMiniLM_L6_V2,
    OpenAIEmbeddingFunction,
)

from src.config import Settings


class GeminiEmbeddingFunction(EmbeddingFunction[Documents]):
    """ChromaDB-compatible embedding function backed by google-genai."""

    def __init__(self, api_key: str, model_name: str = "gemini-embedding-001") -> None:
        from google import genai

        self._client = genai.Client(api_key=api_key)
        self._model_name = model_name

    def __call__(self, input: Documents) -> Embeddings:
        response = self._client.models.embed_content(
            model=self._model_name,
            contents=list(input),
        )
        return [list(emb.values) for emb in response.embeddings]


def build_embedding_function(settings: Settings) -> Any:
    """Instantiate the configured embedding function based on settings."""
    provider = settings.embedding_provider

    if provider == "openai":
        if not settings.openai_api_key:
            raise ValueError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbeddingFunction(
            api_key=settings.openai_api_key,
            model_name="text-embedding-3-small",
        )

    if provider == "gemini":
        if not settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.")
        return GeminiEmbeddingFunction(api_key=settings.gemini_api_key)

    return ONNXMiniLM_L6_V2()

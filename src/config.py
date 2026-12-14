"""Configuration loader for the Mirai Policy Handbook RAG project."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables and .env."""

    project_root: Path
    pdf_path: Path
    chroma_dir: Path
    collection_name: str
    llm_provider: str
    embedding_provider: str
    gemini_api_key: str
    openai_api_key: str
    gemini_model: str
    openai_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_distance: float


def get_settings() -> Settings:
    """Return validated runtime configuration from environment variables."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    pdf_rel = os.getenv("PDF_PATH", "data/handbook.pdf")
    chroma_rel = os.getenv("CHROMA_DIR", "chroma_db")

    pdf_path = Path(pdf_rel)
    if not pdf_path.is_absolute():
        pdf_path = PROJECT_ROOT / pdf_path

    chroma_dir = Path(chroma_rel)
    if not chroma_dir.is_absolute():
        chroma_dir = PROJECT_ROOT / chroma_dir

    gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    openai_key = os.getenv("OPENAI_API_KEY") or ""

    return Settings(
        project_root=PROJECT_ROOT,
        pdf_path=pdf_path,
        chroma_dir=chroma_dir,
        collection_name=os.getenv("COLLECTION_NAME", "mirai_policy_handbook"),
        llm_provider=os.getenv("LLM_PROVIDER", "auto").strip().lower(),
        embedding_provider=os.getenv("EMBEDDING_PROVIDER", "local").strip().lower(),
        gemini_api_key=gemini_key.strip(),
        openai_api_key=openai_key.strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip(),
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "180")),
        top_k=int(os.getenv("TOP_K", "5")),
        max_distance=float(os.getenv("MAX_DISTANCE", "0.85")),
    )

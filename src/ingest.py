"""PDF ingestion, overlapping text chunking, and ChromaDB persistence."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb
from pypdf import PdfReader

from src.config import Settings, get_settings
from src.embeddings import build_embedding_function


@dataclass(frozen=True)
class TextChunk:
    """Single overlapping text chunk with source metadata."""

    chunk_id: str
    page: int
    chunk_index: int
    section: str
    text: str


_NOISE_PATTERNS = (
    re.compile(r"Mirai School of Technology Academic & Hostel Policy Handbook - Official Reference Corpus\s*", re.I),
    re.compile(r"Document Page \d+ of \d+\s*", re.I),
    re.compile(r"Page \d+ of \d+\s*\|\s*Confidential Assessment Corpus - Do Not Distribute\s*", re.I),
    re.compile(r"={10,}\s*"),
)
_SECTION_RE = re.compile(r"(SECTION\s+\d+\.\d+:\s*[^\n]+)", re.I)
_MODULE_RE = re.compile(r"(CHAPTER\s+\d+\s*\|\s*MODULE\s+\d+\.\d+:\s*[^\n]+(?:\n[A-Z &,-]+)?)", re.M)


def _clean_page_text(raw_text: str) -> str:
    """Normalize PDF page text while preserving policy clauses and numbers."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    for pattern in _NOISE_PATTERNS:
        text = pattern.sub("", text)
    # Join wrapped uppercase module continuation lines (e.g. PROTOCOLS, GOVERNANCE, TIMELINES, PROCEDURES).
    text = re.sub(
        r"(CHAPTER\s+\d+\s*\|\s*MODULE\s+\d+\.\d+:[^\n]+)\n([A-Z][A-Z &,-]{2,})\n",
        r"\1 \2\n",
        text,
    )
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_section_title(cleaned_text: str, page: int) -> str:
    """Extract the most specific section or module heading from a page."""
    section_match = _SECTION_RE.search(cleaned_text)
    if section_match:
        return " ".join(section_match.group(1).split())
    module_match = _MODULE_RE.search(cleaned_text)
    if module_match:
        return " ".join(module_match.group(1).split())
    return f"Page {page}"


def load_pdf_pages(pdf_path: Path) -> list[dict[str, object]]:
    """Extract and clean text page-by-page from the target PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages: list[dict[str, object]] = []
    for idx, page_obj in enumerate(reader.pages, start=1):
        raw = page_obj.extract_text() or ""
        cleaned = _clean_page_text(raw)
        if not cleaned:
            continue
        pages.append(
            {
                "page": idx,
                "section": _extract_section_title(cleaned, idx),
                "text": cleaned,
            }
        )
    return pages


def split_text_with_overlap(
    text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[str]:
    """Split text into overlapping chunks preferring paragraph/sentence boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    normalized = text.strip()
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: list[str] = []
    start = 0
    text_len = len(normalized)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            window = normalized[start:end]
            split_at = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind(" "),
            )
            if split_at > int(chunk_size * 0.4):
                end = start + split_at + (1 if normalized[start + split_at] == "." else 0)

        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break

        next_start = max(end - chunk_overlap, start + 1)
        # Align overlap start cleanly to a word boundary when possible.
        if next_start > 0 and next_start < text_len and not normalized[next_start - 1].isspace():
            ws = normalized.find(" ", next_start)
            if ws != -1 and ws < end:
                next_start = ws + 1
        start = next_start

    return chunks


def build_chunks(
    pdf_path: Path,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[TextChunk]:
    """Load PDF pages and produce overlapping TextChunk objects with metadata."""
    pages = load_pdf_pages(pdf_path)
    all_chunks: list[TextChunk] = []

    for page_info in pages:
        page_num = int(page_info["page"])
        section = str(page_info["section"])
        page_text = str(page_info["text"])
        pieces = split_text_with_overlap(
            page_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        for chunk_idx, piece in enumerate(pieces, start=1):
            chunk_id = f"page_{page_num}_chunk_{chunk_idx}"
            contextual_text = f"[Page {page_num} | {section}]\n{piece}"
            all_chunks.append(
                TextChunk(
                    chunk_id=chunk_id,
                    page=page_num,
                    chunk_index=chunk_idx,
                    section=section,
                    text=contextual_text,
                )
            )
    return all_chunks


def get_chroma_collection(
    settings: Settings | None = None,
    force_rebuild: bool = False,
) -> tuple[chromadb.Collection, bool]:
    """Return a persisted ChromaDB collection, ingesting the PDF only if needed.

    Returns (collection, rebuilt_now).
    """
    cfg = settings or get_settings()
    cfg.chroma_dir.mkdir(parents=True, exist_ok=True)

    client = chromadb.PersistentClient(path=str(cfg.chroma_dir))
    embedding_fn = build_embedding_function(cfg)

    if force_rebuild:
        try:
            client.delete_collection(cfg.collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=cfg.collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    if collection.count() > 0 and not force_rebuild:
        return collection, False

    chunks = build_chunks(
        cfg.pdf_path,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    if not chunks:
        raise RuntimeError(f"No text chunks could be extracted from {cfg.pdf_path}")

    batch_size = 64
    for offset in range(0, len(chunks), batch_size):
        batch = chunks[offset : offset + batch_size]
        collection.add(
            ids=[c.chunk_id for c in batch],
            documents=[c.text for c in batch],
            metadatas=[
                {
                    "page": c.page,
                    "chunk_index": c.chunk_index,
                    "chunk_id": c.chunk_id,
                    "section": c.section,
                    "source": cfg.pdf_path.name,
                }
                for c in batch
            ],
        )

    return collection, True

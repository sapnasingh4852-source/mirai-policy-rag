"""Automated tests for PDF ingestion, chunking, ChromaDB persistence, and grounded RAG."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag import answer, ensure_indexed
from src.config import get_settings
from src.ingest import build_chunks, get_chroma_collection, split_text_with_overlap


def test_split_text_with_overlap() -> None:
    text = " ".join(f"word{i}" for i in range(250))
    chunks = split_text_with_overlap(text, chunk_size=300, chunk_overlap=60)
    assert len(chunks) >= 2
    assert all(len(c) <= 300 for c in chunks)
    # Verify overlapping words exist between consecutive chunks.
    first_tail = set(chunks[0].split()[-8:])
    second_head = set(chunks[1].split()[:15])
    assert first_tail & second_head


def test_pdf_ingestion_and_persistence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = get_settings()
    chroma_tmp = tmp_path / "chroma_test"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_tmp))
    monkeypatch.setenv("COLLECTION_NAME", "test_mirai_handbook")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")

    chunks = build_chunks(cfg.pdf_path, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    assert len(chunks) >= 50

    # First load should ingest and build embeddings.
    col1, rebuilt1 = get_chroma_collection(settings=get_settings(), force_rebuild=False)
    assert rebuilt1 is True
    assert col1.count() == len(chunks)

    # Second load must reuse persisted embeddings without rebuilding.
    col2, rebuilt2 = get_chroma_collection(settings=get_settings(), force_rebuild=False)
    assert rebuilt2 is False
    assert col2.count() == len(chunks)


def test_answer_schema_and_grounding(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chroma_tmp = tmp_path / "chroma_rag_test"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_tmp))
    monkeypatch.setenv("COLLECTION_NAME", "test_rag_queries")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")

    ensure_indexed(force_rebuild=False)

    res_attendance = answer("What happens if a student has 72% attendance for the final exam?")
    assert isinstance(res_attendance, dict)
    assert set(res_attendance.keys()) == {"answer", "sources"}
    assert "72%" in res_attendance["answer"]
    assert "DEBARRED" in res_attendance["answer"] or "debarred" in res_attendance["answer"].lower()
    assert any("Page 7" in str(s) for s in res_attendance["sources"])

    res_late_fee = answer("What is the late fee per day for failing to clear fee dues?")
    assert "100" in res_late_fee["answer"]
    assert any("Page 18" in str(s) for s in res_late_fee["sources"])

    res_medical = answer("Within how many days of recovery must medical leave documents be submitted?")
    assert "7 days" in res_medical["answer"]
    assert any("Page 24" in str(s) for s in res_medical["sources"])

    res_club = answer("What percentage of batch signatures is required to propose a new student club?")
    assert "40%" in res_club["answer"]
    assert any("Page 38" in str(s) for s in res_club["sources"])

    res_dress = answer("What is the dress code for hackathons and external representation?")
    assert "formal" in res_dress["answer"].lower()
    assert any("Page 45" in str(s) for s in res_dress["sources"])


def test_not_found_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    chroma_tmp = tmp_path / "chroma_nf_test"
    monkeypatch.setenv("CHROMA_DIR", str(chroma_tmp))
    monkeypatch.setenv("COLLECTION_NAME", "test_nf_queries")
    monkeypatch.setenv("EMBEDDING_PROVIDER", "local")
    monkeypatch.setenv("LLM_PROVIDER", "extractive")

    ensure_indexed(force_rebuild=False)

    # Question completely outside the PDF
    res_outside = answer("What is the Wi-Fi password for the campus library?")
    assert res_outside == {"answer": "[not found]", "sources": []}

    # Trick question referencing boilerplate module header ("hostel residency curfew") with no actual rule in PDF
    res_boilerplate = answer("What is the exact hostel residency curfew timing at night?")
    assert res_boilerplate == {"answer": "[not found]", "sources": []}

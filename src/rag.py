"""Strictly grounded RAG query engine backed by persisted ChromaDB."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.config import Settings, get_settings
from src.ingest import get_chroma_collection

NOT_FOUND_TEXT = "[not found]"

_SYSTEM_PROMPT = """You are a strictly grounded policy question-answering assistant for the Mirai School of Technology Academic & Hostel Policy Handbook.

RULES (MUST FOLLOW STRICTLY):
1. Answer ONLY using the facts explicitly stated in the provided CONTEXT excerpts.
2. Do NOT use external knowledge, prior training, assumptions, or extrapolation.
3. If the provided CONTEXT does not explicitly contain the answer (for example, if it only contains generic module overviews or archival notes without the requested rule, value, or procedure), set "answer" to exactly "[not found]" and "used_chunk_ids" to [].
4. Keep the answer concise, accurate, and faithful to the exact numbers, thresholds, and terms in the CONTEXT.
5. Return valid JSON ONLY with keys:
   {"answer": "<string>", "used_chunk_ids": ["<chunk_id>", ...]}
"""

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "if", "in", "is", "it", "may", "must", "of", "on",
    "or", "should", "that", "the", "their", "this", "to", "what", "when",
    "where", "which", "who", "why", "will", "with", "would",
}

_BOILERPLATE_MARKERS = (
    "establishes the baseline operational procedures",
    "governance standards, and quality assurance metrics applicable to page",
    "practitioners must ensure that routine workflows adhere to documented institutional protocols",
    "maintain verifiable audit logs across all stages of execution",
    "teams are required to conduct periodic reviews of system state",
    "documentation completeness, and safety margins",
    "shall be archived in the central repository at the conclusion",
    "for longitudinal review",
    "no external assumptions or unverified parameters may be substituted",
    "explicit tables contained within this 50-page manual",
    "refer to the specific numbered sections of this handbook for exact quantitative thresholds",
    "timelines, and escalation contacts",
    "all personnel and automated auditing systems reviewing",
    "must verify the numerical thresholds and procedural steps stated on page",
    "any deviation from the explicit parameters documented in this section requires",
)


@dataclass(frozen=True)
class RetrievedChunk:
    """Single retrieved chunk with similarity distance and metadata."""

    chunk_id: str
    page: int
    section: str
    document: str
    distance: float

    @property
    def source_label(self) -> str:
        return f"Page {self.page} ({self.chunk_id})"


@lru_cache(maxsize=4)
def _cached_collection(chroma_dir: str, collection_name: str, embedding_provider: str):
    """Cache the persisted ChromaDB collection handle across calls."""
    settings = get_settings()
    collection, _ = get_chroma_collection(settings=settings, force_rebuild=False)
    return collection


def ensure_indexed(force_rebuild: bool = False, settings: Settings | None = None) -> tuple[int, bool]:
    """Ensure the PDF is indexed in ChromaDB and return (chunk_count, rebuilt_now)."""
    cfg = settings or get_settings()
    collection, rebuilt = get_chroma_collection(settings=cfg, force_rebuild=force_rebuild)
    _cached_collection.cache_clear()
    return collection.count(), rebuilt


def retrieve_chunks(
    question: str,
    settings: Settings | None = None,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-k candidate chunks from the persisted ChromaDB collection."""
    cfg = settings or get_settings()
    collection = _cached_collection(
        str(cfg.chroma_dir),
        cfg.collection_name,
        cfg.embedding_provider,
    )
    k = top_k or cfg.top_k
    results = collection.query(
        query_texts=[question],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (results.get("ids") or [[]])[0]
    docs = (results.get("documents") or [[]])[0]
    metas = (results.get("metadatas") or [[]])[0]
    dists = (results.get("distances") or [[]])[0]

    chunks: list[RetrievedChunk] = []
    for chunk_id, doc, meta, dist in zip(ids, docs, metas, dists):
        page = int((meta or {}).get("page", 0))
        section = str((meta or {}).get("section", f"Page {page}"))
        chunks.append(
            RetrievedChunk(
                chunk_id=str(chunk_id),
                page=page,
                section=section,
                document=str(doc),
                distance=float(dist),
            )
        )
    return chunks


def _resolve_llm_provider(cfg: Settings) -> str:
    """Resolve active LLM provider from configuration and available keys."""
    if cfg.llm_provider in {"gemini", "openai", "extractive"}:
        return cfg.llm_provider
    if cfg.gemini_api_key:
        return "gemini"
    if cfg.openai_api_key:
        return "openai"
    return "extractive"


def _format_context(chunks: list[RetrievedChunk]) -> str:
    """Format retrieved chunks with explicit IDs and page numbers for grounding."""
    blocks = []
    for chunk in chunks:
        blocks.append(
            f"--- CHUNK_ID: {chunk.chunk_id} | PAGE: {chunk.page} | SECTION: {chunk.section} ---\n"
            f"{chunk.document}"
        )
    return "\n\n".join(blocks)


def _parse_llm_json(raw_text: str, valid_chunks: list[RetrievedChunk]) -> dict[str, Any]:
    """Parse structured JSON output from an LLM with strict [not found] enforcement."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()

    chunk_map = {c.chunk_id: c for c in valid_chunks}

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        if NOT_FOUND_TEXT in cleaned.lower():
            return {"answer": NOT_FOUND_TEXT, "sources": []}
        return {
            "answer": cleaned if cleaned else NOT_FOUND_TEXT,
            "sources": [valid_chunks[0].source_label] if cleaned and valid_chunks else [],
        }

    ans = str(parsed.get("answer", "")).strip()
    if not ans or NOT_FOUND_TEXT in ans.lower():
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    used_ids = parsed.get("used_chunk_ids") or []
    sources: list[str] = []
    for cid in used_ids:
        chunk = chunk_map.get(str(cid))
        if chunk and chunk.source_label not in sources:
            sources.append(chunk.source_label)

    if not sources and valid_chunks:
        sources = [valid_chunks[0].source_label]

    return {"answer": ans, "sources": sources}


def _generate_with_gemini(question: str, chunks: list[RetrievedChunk], cfg: Settings) -> dict[str, Any]:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=cfg.gemini_api_key)
    prompt = f"CONTEXT:\n{_format_context(chunks)}\n\nQUESTION: {question}"
    response = client.models.generate_content(
        model=cfg.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
        ),
    )
    return _parse_llm_json(response.text or "", chunks)


def _generate_with_openai(question: str, chunks: list[RetrievedChunk], cfg: Settings) -> dict[str, Any]:
    from openai import OpenAI

    client = OpenAI(api_key=cfg.openai_api_key)
    prompt = f"CONTEXT:\n{_format_context(chunks)}\n\nQUESTION: {question}"
    response = client.chat.completions.create(
        model=cfg.openai_model,
        temperature=0.0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
    )
    content = response.choices[0].message.content or ""
    return _parse_llm_json(content, chunks)


def _content_tokens(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-z0-9]+", text.lower()))
    return {t for t in tokens if t not in _STOPWORDS and len(t) > 1}


def _strip_boilerplate_lines(doc: str) -> str:
    """Keep substantive policy body sentences and drop generic handbook boilerplate."""
    # Remove any Operational Compliance Note footer block (and partial wrapped tail).
    cleaned_doc = re.sub(
        r"Operational Compliance Note\s*\(Ref-[^)]+\):.*$",
        "",
        doc,
        flags=re.I | re.S,
    )
    section_headers: list[str] = []
    body_lines: list[str] = []
    for line in cleaned_doc.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("[Page "):
            continue
        lower = stripped.lower()
        if re.match(r"^(1\. overview of|2\. standard procedural guidelines|3\. archival & verification notes)", lower):
            continue
        if re.match(r"^chapter \d+\s*\|\s*module", lower):
            continue
        if re.match(r"^section\s+\d+\.\d+:", lower):
            section_headers.append(stripped)
            continue
        body_lines.append(stripped)

    joined = " ".join(body_lines)
    # Split into sentences to drop partial boilerplate fragments created by chunk overlap.
    sentences = re.split(r"(?<=[.!?])\s+", joined)
    kept_sentences = [
        s.strip()
        for s in sentences
        if s.strip() and not any(marker in s.lower() for marker in _BOILERPLATE_MARKERS)
    ]
    # Drop incomplete trailing fragments without terminal punctuation that match boilerplate prefixes.
    if kept_sentences and not kept_sentences[-1].endswith((".", "!", "?", ")")):
        tail_lower = kept_sentences[-1].lower()
        if any(tail_lower in marker or marker.startswith(tail_lower) for marker in _BOILERPLATE_MARKERS):
            kept_sentences.pop()
    body_text = " ".join(kept_sentences).strip()
    if not body_text:
        return ""
    if section_headers:
        return f"{section_headers[0]}\n{body_text}"
    return body_text


def _generate_extractive(question: str, chunks: list[RetrievedChunk]) -> dict[str, Any]:
    """Deterministic zero-API-key grounded fallback over retrieved chunks."""
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    scored: list[tuple[float, RetrievedChunk, str]] = []
    for chunk in chunks:
        body = _strip_boilerplate_lines(chunk.document)
        if not body:
            continue
        # Remove the section heading line when measuring substantive body overlap.
        body_lines = [ln for ln in body.splitlines() if not ln.upper().startswith("SECTION ")]
        substantive = " ".join(body_lines).strip()
        if not substantive:
            continue
        s_tokens = _content_tokens(body)
        overlap = len(q_tokens & s_tokens)
        if overlap == 0:
            continue
        score = (overlap / len(q_tokens)) - (0.15 * chunk.distance)
        scored.append((score, chunk, body))

    if not scored:
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    scored.sort(key=lambda item: item[0], reverse=True)
    best_score, best_chunk, best_body = scored[0]
    best_overlap = len(q_tokens & _content_tokens(best_body))

    # Require meaningful keyword grounding so out-of-corpus queries return [not found].
    if best_overlap < 2 and (best_overlap / max(len(q_tokens), 1)) < 0.35:
        return {"answer": NOT_FOUND_TEXT, "sources": []}
    if best_score <= 0.15:
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    # Merge adjacent chunks from the same page if both match, preserving chunk order.
    same_page_chunks = sorted(
        [
            (c.chunk_id, c, b)
            for _, c, b in scored
            if c.page == best_chunk.page and len(q_tokens & _content_tokens(b)) >= 1
        ],
        key=lambda item: item[0],
    )
    sources: list[str] = []
    merged_parts: list[str] = []
    for _, c, b in same_page_chunks:
        if c.source_label not in sources:
            sources.append(c.source_label)
        cleaned_b = re.sub(r"^SECTION\s+\d+\.\d+:\s*[^\n]+\n?", "", b, flags=re.I).strip()
        if cleaned_b:
            merged_parts.append(cleaned_b)

    if not merged_parts:
        clean_answer = re.sub(r"^SECTION\s+\d+\.\d+:\s*[^\n]+\n?", "", best_body, flags=re.I).strip()
        return {"answer": clean_answer or best_body, "sources": [best_chunk.source_label]}

    combined = merged_parts[0]
    for nxt in merged_parts[1:]:
        # Stitch overlapping tail/head cleanly if present.
        overlap_idx = 0
        max_check = min(len(combined), len(nxt), 250)
        for k in range(max_check, 20, -1):
            if combined.endswith(nxt[:k]):
                overlap_idx = k
                break
        if overlap_idx:
            combined = combined + nxt[overlap_idx:]
        elif nxt not in combined:
            combined = f"{combined} {nxt}"

    return {
        "answer": combined.strip(),
        "sources": sources,
    }


def answer(question: str) -> dict[str, Any]:
    """Answer a question strictly from the persisted policy PDF vector store.

    Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}.
    """
    if not isinstance(question, str) or not question.strip():
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    cfg = get_settings()
    candidates = retrieve_chunks(question.strip(), settings=cfg)
    relevant = [c for c in candidates if c.distance <= cfg.max_distance]
    if not relevant:
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    provider = _resolve_llm_provider(cfg)
    if provider == "gemini":
        if not cfg.gemini_api_key:
            raise ValueError("GEMINI_API_KEY must be set in .env or environment when LLM_PROVIDER=gemini.")
        return _generate_with_gemini(question.strip(), relevant, cfg)

    if provider == "openai":
        if not cfg.openai_api_key:
            raise ValueError("OPENAI_API_KEY must be set in .env or environment when LLM_PROVIDER=openai.")
        return _generate_with_openai(question.strip(), relevant, cfg)

    return _generate_extractive(question.strip(), relevant)

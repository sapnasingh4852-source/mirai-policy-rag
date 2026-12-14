# Mirai Policy Handbook RAG System

A strictly grounded Retrieval-Augmented Generation (RAG) system built over the **Mirai School of Technology Academic & Hostel Policy Handbook** (`data/handbook.pdf`, 50 pages) using **ChromaDB** for local persistent vector storage.

## RAG Architecture & Workflow

```mermaid
flowchart LR
    PDF["Assigned PDF<br/>(data/handbook.pdf)"] --> Ingest["PDF Ingestion<br/>(pypdf page extraction & cleanup)"]
    Ingest --> Chunk["Overlapping Text Chunking<br/>(chunk_size=900, overlap=180)"]
    Chunk --> Embed["Embedding Generation<br/>(Local ONNX all-MiniLM-L6-v2 / Gemini / OpenAI)"]
    Embed --> Chroma[("Persisted ChromaDB<br/>(./chroma_db, cosine)")]
    Query["User Question"] --> QEmbed["Query Embedding"]
    QEmbed --> Chroma
    Chroma -->|"Top-K Chunks + Distance Filter"| Prompt["Strict Grounding Prompt / Verifier"]
    Prompt -->|"Grounded Answer + Page/Chunk IDs"| Out["answer(question) -> dict"]
    Prompt -->|"Insufficient Context"| NF["[not found]"]
```

### Key Components
1. **PDF Ingestion (`src/ingest.py`)**: Extracts text page-by-page using `pypdf`, normalizes whitespace, strips repetitive corpus header/footer lines, and extracts section/module headings as chunk metadata (`page`, `chunk_id`, `chunk_index`, `section`, `source`).
2. **Text Chunking (`src/ingest.py`)**: `split_text_with_overlap()` splits each page into overlapping chunks (`CHUNK_SIZE=900`, `CHUNK_OVERLAP=180`) aligned to paragraph/sentence boundaries so policy clauses and numeric thresholds remain intact across boundaries.
3. **Embedding Generation (`src/embeddings.py`)**: Supports local offline embeddings via ChromaDB's `ONNXMiniLM_L6_V2` (`EMBEDDING_PROVIDER=local`, default) as well as `openai` (`text-embedding-3-small`) and `gemini` (`gemini-embedding-001`) configured via `.env`.
4. **Vector Database & Persistence (`src/ingest.py`)**: Uses `chromadb.PersistentClient` (`CHROMA_DIR=chroma_db`) with cosine similarity (`hnsw:space=cosine`). On subsequent runs, `get_chroma_collection()` detects existing persisted vectors (`collection.count() > 0`) and reloads them without regenerating embeddings unless `--rebuild` is passed.
5. **Strict Grounding & `[not found]` Handling (`src/rag.py`)**:
   - Exposes `answer(question: str) -> dict` returning `{"answer": <str>, "sources": [<page_or_chunk_id>, ...]}` (also re-exported from top-level `rag.py`).
   - Enforces cosine distance filtering (`MAX_DISTANCE=0.85`), strict context-only LLM prompting (`temperature=0.0`, JSON output with `used_chunk_ids`) when `GEMINI_API_KEY` or `OPENAI_API_KEY` is provided in `.env`, and a deterministic extractive fallback (`LLM_PROVIDER=extractive` when no API key is configured).
   - Returns exactly `{"answer": "[not found]", "sources": []}` when the answer is unavailable in the PDF (including queries targeting generic module headers that lack substantive rules).

## Project Structure

```text
mirai-policy-rag/
├── data/
│   └── handbook.pdf          # Assigned 50-page policy handbook PDF
├── src/
│   ├── config.py             # .env & environment variable loader
│   ├── embeddings.py         # Local ONNX, Gemini, and OpenAI embedding factories
│   ├── ingest.py             # PDF extraction, overlapping chunking, ChromaDB persistence
│   ├── rag.py                # Retrieval, strict grounding, and answer() implementation
│   └── render_screenshot.py  # Execution output PNG generator
├── tests/
│   └── test_rag.py           # Pytest suite for chunking, persistence, grounding, [not found]
├── rag.py                    # Top-level module exporting answer(question: str) -> dict
├── main.py                   # CLI runner for indexing, batch Q1-Q5, and interactive Q&A
├── .env.example              # Environment variable template (no hardcoded secrets)
├── pyproject.toml
└── requirements.txt
```

## Setup & Usage

```bash
# 1. Create virtual environment and install dependencies
uv venv --python 3.13 .venv
uv pip install --python .venv/bin/python -r requirements.txt

# 2. Configure environment variables
cp .env.example .env
# Optional: add GEMINI_API_KEY or OPENAI_API_KEY in .env

# 3. Run automated tests
.venv/bin/pytest -v

# 4. Run CLI (first run indexes PDF into ./chroma_db; later runs load persisted DB)
.venv/bin/python main.py --question "What happens if a student has 72% attendance?"
.venv/bin/python main.py --questions-file questions.json --output-json results.json --screenshot assets/execution_screenshot.png
```

## Assessment Questions (Q1–Q5)

> Evaluated against the assigned PDF (`data/handbook.pdf` — *Mirai School of Technology Academic & Hostel Policy Handbook*, 50 pages). Because none of Q1–Q5 exist in the assigned handbook, the strictly grounded RAG pipeline returns `[not found]` without hallucinating or relying on external knowledge.

| ID | Assessment Question | Expected Answer | Actual Generated Answer | Source References |
| --- | --- | --- | --- | --- |
| Q1 | What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%? | `[not found]` | `[not found]` | `[]` |
| Q2 | When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins? | `[not found]` | `[not found]` | `[]` |
| Q3 | What is TitanCloud's current stock ticker price on the NASDAQ exchange? | `[not found]` | `[not found]` | `[]` |
| Q4 | How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure? | `[not found]` | `[not found]` | `[]` |
| Q5 | What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` | `[not found]` | `[]` |

## Execution Screenshot

![Project Execution Output](assets/execution_screenshot.png)

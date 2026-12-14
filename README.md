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

> Evaluated against the assigned PDF (`data/handbook.pdf` — *Mirai School of Technology Academic & Hostel Policy Handbook*, 50 pages).

| ID | Assessment Question | Expected Answer | Actual Generated Answer | Source References |
| --- | --- | --- | --- | --- |
| Q1 | I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination? | 4 marks (60%–74.99% tier); strictly DEBARRED (not eligible) from the Final Exam since 72% is below 75%, unless condoned via an approved medical exemption buffer (up to 15%). | Attendance carries a mandatory 10% weightage across all courses offered at Mirai School of Technology. Marks for the attendance component are awarded strictly according to the following tier table: - 90% and above: 10 marks - 80% to 89.99%: 8 marks - 75% to 79.99%: 6 marks - 60% to 74.99%: 4 marks - Below 60%: 0 marks DEBARMENT POLICY & FINAL EXAM ELIGIBILITY: Every student must maintain a minimum of 75% attendance to be eligible to sit for the End-Semester Final Examination. A student with 72% attendance receives 4 marks in the attendance evaluation tier, but because 72% is below the mandatory 75% eligibility threshold, the student is strictly DEBARRED (not eligible) from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%). | `Page 7 (page_7_chunk_1)`, `Page 7 (page_7_chunk_2)` |
| Q2 | Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period? | Within 7 days of recovery (counted from the last day of illness or treatment). Late requests are NOT accepted under any circumstances; the absence is treated as an unauthorized absence and counts against attendance with zero relaxation, even if genuine. | All supporting documents for Medical Leave (registered medical practitioner certificate, prescription, and discharge summary) must be submitted to the Campus Manager within 7 days of recovery (counted from the last day of illness or treatment). CONSEQUENCES OF LATE SUBMISSION: Requests submitted after the 7-day window will NOT be accepted under any circumstances. The absence will be treated as a regular unauthorized absence and will count against the student’s attendance percentage with zero relaxation granted, even if the illness was genuine. | `Page 24 (page_24_chunk_1)` |
| Q3 | What is the monthly subscription fee for using the campus swimming pool and indoor squash court? | `[not found]` | `[not found]` | `[]` |
| Q4 | What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first? | At least 40% of total batch students; the designated Faculty Coordinator reviews the proposal and budget first for feasibility approval before forwarding it to Management (students must never bypass the Faculty Coordinator). | Students interested in establishing a new student club must first demonstrate verifiable support from at least 40% of the total batch students. Once the 40% batch signature threshold is met, the formal proposal and budget must be submitted to the designated Faculty Coordinator for initial review and feasibility approval before the Faculty Coordinator forwards it to Management. Students must never bypass the Faculty Coordinator to approach Management directly. | `Page 38 (page_38_chunk_1)` |
| Q5 | What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network? | `[not found]` | `[not found]` | `[]` |

## Execution Screenshot

![Project Execution Output](assets/execution_screenshot.png)

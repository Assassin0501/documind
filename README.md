# DocuMind — Enterprise 6-Layer RAG Copilot

> **Production-grade Retrieval-Augmented Generation system** implementing a complete **6-layer advanced pipeline**, interactive citation inspector, evaluation dashboard, and free-tier resilience — powered by Google Gemini AI + local CPU reranking.

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.60+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Gemini_3.5_Flash--Lite-4285F4?logo=google&logoColor=white)](https://ai.google.dev)

---

## Features (Phases 1–5 Complete)

- [x] **Document Ingestion** — Upload PDF, DOCX, TXT, Markdown files (`<= 50 MB`)
- [x] **Semantic Chunking** — Token-aware chunking (`512` tokens, `50` overlap) with sentence boundaries
- [x] **Gemini Embeddings** — 3072-dim vectors via `gemini-embedding-001` (batch 100 + retry backoff)
- [x] **ChromaDB Vector Store** — Persistent local cosine HNSW collection (`documind_chunks`)
- [x] **Okapi BM25 Sparse Search** — Exact keyword/code-preserving index hydrated safely from SQLite on startup
- [x] **HyDE Query Transformation** — Hypothetical Document Embeddings with graceful timeout/429 fallback
- [x] **Hybrid Retrieval + RRF Fusion** — Reciprocal Rank Fusion (`RRF_K=60`) merging dense top-20 + BM25 top-20
- [x] **Local CPU Cross-Encoder Reranking** — `cross-encoder/ms-marco-MiniLM-L-6-v2` re-scores top-20 → top-5 (sigmoid normalized)
- [x] **Async Streaming Generation** — Native `client.aio.models.generate_content_stream` (`gemini-3.5-flash-lite`, `30s` timeout, fallback chain: `gemini-3.1-flash-lite` → `gemini-3-flash-preview`)
- [x] **Inline Citations & Inspector Panel** — `[1]`, `[2]` markers, `Cited` vs `Retrieved` pills, query-term highlighting, and dedicated **Sources** tab
- [x] **Live Pipeline Trace & Toggles** — Per-answer trace strip (`HyDE`, `Dense`, `BM25`, `RRF`, `Reranked`) + sidebar toggles
- [x] **Persistent Chat History** — SQLite conversation storage with sidebar **Recent chats** switcher and deletion
- [x] **RAG Evaluation Suite & Dashboard** — Tracks Faithfulness, Context Precision, Context Recall, and Answer Relevance (auto-uses `ragas` when installed; built-in Gemini judge + embedding cosine evaluator otherwise) with KPI cards, charts, and run history
- [x] **Docker & GitHub Pages Hub** — `Dockerfile`, `docker-compose.yml`, and static portfolio landing page at `docs/index.html`

---

## 6-Layer Architecture

```text
┌────────────────────────────────────────────────────────────────────────┐
│  1. INGESTION                                               ✅ Phase 1 │
│  PDF/DOCX/TXT/MD → Semantic Chunking → Gemini Embed → ChromaDB + BM25  │
├────────────────────────────────────────────────────────────────────────┤
│  2. QUERY PROCESSING                                        ✅ Phase 3 │
│  User Query → HyDE Hypothetical Passage (timeout/429-safe fallback)    │
├────────────────────────────────────────────────────────────────────────┤
│  3. HYBRID RETRIEVAL                                        ✅ Phase 3 │
│  ChromaDB Dense (top-20) + Okapi BM25 Sparse (top-20, raw query)       │
├────────────────────────────────────────────────────────────────────────┤
│  4. FUSION                                                  ✅ Phase 3 │
│  Reciprocal Rank Fusion (RRF_K = 60) → deduplicated top-20             │
├────────────────────────────────────────────────────────────────────────┤
│  5. RERANKING                                               ✅ Phase 3 │
│  Cross-Encoder (ms-marco-MiniLM-L-6-v2, CPU) → top-5 (sigmoid [0,1])   │
├────────────────────────────────────────────────────────────────────────┤
│  6. GENERATION & CITATIONS                           ✅ Phases 2 & 4–5 │
│  Async gemini-3.5-flash-lite SSE → [1][2] citations + eval tracking    │
└────────────────────────────────────────────────────────────────────────┘
```

- **Technical Diagram:** [docs/documind_architecture.drawio](docs/documind_architecture.drawio)
- **Non-Technical UML Sequence Diagrams:** [docs/documind_sequence_nontechnical.drawio](docs/documind_sequence_nontechnical.drawio) · [Plain-English Guide](docs/NON_TECHNICAL_EXPLANATION.md)
- **External Dependencies & Checklists:** [docs/DEPLOYMENT_AND_DEPENDENCIES.md](docs/DEPLOYMENT_AND_DEPENDENCIES.md)
- **GitHub Pages Landing Page:** `docs/index.html` (enable **Settings → Pages → Deploy from branch `main` / `/docs`**)

---

## Quick Start

```powershell
# 1. Virtual environment
python -m venv venv
venv\Scripts\activate            # Windows (macOS/Linux: source venv/bin/activate)

# 2. Install dependencies (CPU-only PyTorch avoids large CUDA wheels)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 3. Configure environment
copy .env.example .env
# Set GEMINI_API_KEY in .env (https://aistudio.google.com/apikey)

# 4. Run Backend (Terminal 1)
uvicorn app.main:app --port 8000

# 5. Run Frontend (Terminal 2)
streamlit run frontend/app.py --server.port 8501
```

Open [http://localhost:8501](http://localhost:8501).

### Docker Compose
```bash
docker-compose up --build
```

---

## Phase Changelog

- **Phase 1 — Foundation ✅:** Scaffolding, FastAPI `/health`, document parsing/chunking, SQLite ORM, `GeminiEmbedder`, 29 unit tests.
- **Phase 2 — Core RAG & UI Fixes ✅:** ChromaDB integration, async Gemini streaming (`gemini-3.5-flash-lite` + timeout + free-tier fallback chain), SSE chat, UI consistency polish, `chat_input` ordering fix, E2E QA suite.
- **Phase 3 — Advanced Retrieval ✅:** Okapi BM25 (`bm25_index.py` hydrated from SQLite), HyDE (`query_transform.py`), Hybrid RRF (`retriever.py`), local CPU cross-encoder (`reranker.py`), wired into `pipeline.py` with upload/delete sync and sidebar toggles.
- **Phase 4 — Citations & Polish ✅:** Inline `Cited` vs `Retrieved` pills, safe query-term highlighting, dedicated **Sources** inspector tab (`render_citation_panel`), pipeline trace chips, and sidebar **Recent chats** switcher (`GET /api/chat/conversations`).
- **Phase 5 — Evaluation & Portfolio Readiness ✅:** Implemented `evaluation/eval_runner.py`, `POST /api/eval/run` & `GET /api/eval/results`, interactive Evaluation dashboard with KPI cards & charts, and GitHub Pages landing page (`docs/index.html`).

---

## License

MIT License.

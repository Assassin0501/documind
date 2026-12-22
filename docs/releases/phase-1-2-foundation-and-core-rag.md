# Feature Release Specification: Foundation, Core RAG Pipeline & UI Consistency (Phase 1–2 Baseline)

- **Branch:** `feature/phase-2-core-rag-and-ui` → `dev` → `staging` → `main`
- **Date:** `2026-12-12`
- **Target Phase:** `Phase 1 & Phase 2 (Baseline)`
- **Status:** `Ready for PR to dev`

---

## 1. Feature Specification
- **Goal:** Establish the production-grade FastAPI + Streamlit RAG foundation (Phase 1), implement the working Naive Vector RAG pipeline with streaming SSE + inline citations (Phase 2), stabilize the Streamlit 1.60 UI, and add architecture/UML documentation plus repeatable engineering skills.
- **User-Facing Behavior:**
  - Users can upload PDF, DOCX, TXT, or Markdown files in the sidebar, track ingestion status (`READY`), and delete documents with full storage cleanup.
  - Users can ask natural-language questions and receive streaming Gemini answers with inline `[1]`, `[2]` citations backed by expandable source cards showing document name, page number, relevance score, and chunk text.
- **Technical Summary:**
  - Async FastAPI backend (`app/main.py`) with document & chat routers, async SQLite (`aiosqlite`), persistent ChromaDB (`documind_chunks`), `GeminiEmbedder` (`gemini-embedding-001`), and `Generator` (`gemini-3.6-flash` via `generate_content_stream`).
  - Streamlit frontend styled via native `.streamlit/config.toml` theming and glassmorphism `styles.css`, with proper Material Symbols preservation and welcome-card clearing.
- **Acceptance Criteria:**
  - [x] `GET /health` reports Gemini API, SQLite, document count, and chunk count.
  - [x] Document upload parses, chunks (`512` tokens, `50` overlap), embeds (`3072`-dim), and stores in ChromaDB + SQLite.
  - [x] `POST /api/chat/stream` emits `sources`, `token`, and `done` SSE events and persists turns in `chat_history`.
  - [x] Sidebar icons, uploader dropzone, long-filename cards, and first-turn welcome state render cleanly in Streamlit 1.60+.

---

## 2. Files Created / Changed & Why

| File Path | Change Type | Why It Changed |
| :--- | :--- | :--- |
| `.gitignore`, `.env.example`, `requirements.txt` | Added / Modified | Ignore secrets/runtime DBs/`.agents/` skills, document env vars, pin dependencies |
| `Dockerfile`, `docker-compose.yml` | Added | Containerize backend (`8000`) and frontend (`8501`) services |
| `app/config.py`, `app/main.py`, `app/models/schemas.py` | Added / Modified | Centralized config (`gemini-3.5-flash-lite` + fallbacks + `30s` timeout), FastAPI lifespan, CORS, `/health` exposing `llm_model` & `embedding_model` |
| `app/models/database.py`, `app/models/schemas.py` | Added | Async SQLAlchemy tables (`documents`, `chunks`, `chat_history`) & Pydantic API contracts |
| `app/core/ingestion.py`, `app/utils/text_processing.py` | Added | PyMuPDF/DOCX/TXT/MD parsing, NFC cleaning, Python 3.14-safe sentence splitting, semantic chunking |
| `app/core/embeddings.py` | Added | `GeminiEmbedder` (`gemini-embedding-001`) with batching (`100`) and exponential backoff |
| `app/core/vectorstore.py` | Modified | Persistent ChromaDB client, cosine similarity query, upsert, metadata deletion |
| `app/core/generator.py` | Modified | Citation-grounded prompt, native async `aio.models.generate_content_stream()`, HTTP timeout (`30s`), free-tier fallback chain |
| `app/core/pipeline.py`, `app/utils/citation_mapper.py` | Modified | End-to-end Naive RAG orchestrator (`query` / `query_stream`), empty-response guard, history load/save, `[1][2]` mapping |
| `app/api/routes_documents.py`, `app/api/routes_chat.py`, `app/api/routes_eval.py` | Added / Modified | Upload/list/delete endpoints, chat + SSE stream + history endpoints, Phase 5 eval stubs |
| `app/core/bm25_index.py`, `retriever.py`, `reranker.py`, `query_transform.py` | Added | Phase 3 stubs scaffolded for hybrid retrieval, RRF, CPU reranking, and HyDE |
| `.streamlit/config.toml`, `frontend/assets/styles.css` | Modified | Native Inter font, `maxUploadSize=50`, tab pill padding, dropzone wrapping, primary/secondary buttons, card overflow fixes |
| `frontend/app.py`, `document_manager.py`, `chat_interface.py`, `citation_viewer.py`, `eval_dashboard.py` | Modified | Preserved Material icons, fixed `chat_input` order above/below container, error UI (no empty bubble), truthful footer model from `/health`, singular/plural counts, word-boundary snippet truncation |
| `tests/test_ingestion.py`, `tests/test_e2e.py` | Added | 29 unit tests for ingestion + E2E API/SSE integration test |
| `docs/documind_architecture.drawio`, `docs/documind_sequence_nontechnical.drawio`, `docs/NON_TECHNICAL_EXPLANATION.md`, `docs/DEPLOYMENT_AND_DEPENDENCIES.md` | Added | Visual draw.io architecture, non-technical UML sequence models, and dependency/deployment docs |

---

## 3. Impacted Modules & Blast Radius

| Module / Layer | How It Is Impacted | Risk Level | Regression Notes |
| :--- | :--- | :--- | :--- |
| **Backend API** (`routes_documents.py`, `routes_chat.py`) | New endpoints & SSE event format (`sources`, `token`, `done`, `error`) | Medium | Verify `/api/documents/upload`, `/api/chat/stream`, and delete cleanup |
| **Core RAG** (`pipeline.py`, `generator.py`, `vectorstore.py`) | Uses `gemini-3.6-flash` + `generate_content_stream()` + ChromaDB cosine query | Medium | Watch Gemini free-tier quota (`429`) and SDK streaming method signature |
| **Storage** (`data/documind.db`, `data/chroma_db/`) | Initializes 3 SQLite tables + `documind_chunks` collection | Low | Ensure `data/` is excluded from Git and writable locally |
| **Frontend** (`frontend/app.py`, `styles.css`, components) | Native theming + `st.empty()` welcome slot + truncated sidebar cards | Low | Check icons, dropzone, and long filenames in live browser |

---

## 4. External Dependencies & Verification Prerequisites

See full matrix in [DEPLOYMENT_AND_DEPENDENCIES.md](../DEPLOYMENT_AND_DEPENDENCIES.md). Key items for this release:
- Valid `GEMINI_API_KEY` in local `.env` with active quota for `gemini-embedding-001` and `gemini-3.6-flash`.
- Python `3.12+` virtual environment (`venv/`) with `requirements.txt` installed.
- Writable local `data/uploads/`, `data/chroma_db/`, `data/documind.db`.
- Free local TCP ports `8000` (FastAPI) and `8501` (Streamlit).
- Internet access to Google Gemini API and `fonts.googleapis.com` (Inter font).

---

## 5. Automated Checks Run

- `venv\Scripts\pytest.exe tests\test_ingestion.py tests\test_generator_qa.py -v`: `34/34` unit tests passing (`2.60s`).
- `py_compile`: passed on all modified backend and frontend Python files.
- Streamlit `AppTest` (`-W error::DeprecationWarning`): `6/6` cases passed (backend offline, SSE error event, empty SSE stream, request timeout, HTTP 500, happy SSE stream).
- Live backend E2E QA suite (`.pdf`, `.docx`, `.txt`, `.md` uploads, `400`/`404`/`422`/`501` errors, cross-doc non-streaming & SSE streaming chat, unanswerable refusal, empty-KB handling, history `GET`/`DELETE`, strict disk/SQLite/ChromaDB cleanup): all passed.
- Live Chrome UI walkthrough (`http://localhost:8501`): verified Material icons, `1 doc · 71 chunks`, `Powered by gemini-3.5-flash-lite`, `50MB per file`, active tab pill padding, `chat_input` strictly below Turn 1 & Turn 2, word-boundary snippet truncation, `New chat` reset, `0` JS errors / `0` warnings.
- `docs/documind_architecture.drawio` & `docs/documind_sequence_nontechnical.drawio`: XML-validated cleanly.

---

## 6. Post-Deployment Verification Checklist (For `dev` Testing)

- [ ] `GET http://localhost:8000/health` returns `200` with `"gemini_api": "connected"` and `"database": "connected"`.
- [ ] `http://localhost:8501` renders crisp Material icons (no `keyboard_double` or `uploadpload` text).
- [ ] Upload a PDF/DOCX/TXT/MD file → shows `READY` badge cleanly without clipping long filenames.
- [ ] Ask a question → welcome card disappears immediately, answer streams token-by-token, `[1][2]` citations expand to show source quotes & page numbers.
- [ ] Ask a follow-up question → conversation history persists in SQLite across turns.
- [ ] Delete the uploaded test document → disappears from UI, `data/uploads/`, SQLite, and ChromaDB.

---

## 7. Rollback Plan
- Since this is the initial baseline release into `dev`, any follow-up fix can be pushed via a new `feature/<fix-slug>` branch or reverted cleanly on `dev` with `git revert <merge-commit>` without affecting `staging` or `main`.

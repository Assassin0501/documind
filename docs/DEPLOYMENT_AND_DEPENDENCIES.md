# DocuMind — External Dependencies & Post-Deployment Checklist

Use this reference before testing any `dev`, `staging`, or `main` build. Every dependency below can affect whether DocuMind works end-to-end.

---

## 1. External Dependencies Matrix

### A. Cloud APIs & Credentials (Required Now — Phase 1 & 2)

| Dependency | Purpose | Configuration / Source | Failure Mode If Missing or Broken |
| :--- | :--- | :--- | :--- |
| **Google Gemini API Key** | Authenticates embeddings + LLM generation | `.env` → `GEMINI_API_KEY` | `/health` reports `"gemini_api": "missing_key"` or `"error"`; uploads skip embeddings; chat returns errors |
| **Gemini Embedding Model** (`gemini-embedding-001`) | Generates 3072-dim vectors (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`) | `app/config.py` (`EMBEDDING_MODEL`, `EMBEDDING_DIMENSIONS=3072`) | Document ingestion fails to vectorize; queries cannot search ChromaDB |
| **Gemini LLM** (`gemini-3.5-flash-lite` + fallbacks) | Generates & streams answers via native async `aio.models.generate_content_stream` (`30s` timeout, fallback chain: `gemini-3.1-flash-lite`, `gemini-3-flash-preview`) | `app/config.py` (`LLM_MODEL`, `LLM_FALLBACK_MODELS`, `LLM_TIMEOUT_SECONDS`) | Chat stream returns `error` SSE event if all free-tier candidates time out / hit 429 / 503 |
| **Gemini Free-Tier Quota** | Rate limits (RPM / TPM / RPD) on AI Studio free tier | Google AI Studio dashboard | Batch uploads (>100 chunks) or rapid consecutive queries trigger 429 backoff/errors |
| **Google Fonts CDN** | Loads `Inter` typography for Streamlit UI | `.streamlit/config.toml` (`fonts.googleapis.com`) | Falls back to system sans-serif if offline (icons still work because `Material Symbols Rounded` is bundled by Streamlit) |

### B. Local Runtime, OS & Filesystem Dependencies (Required Now)

| Dependency | Purpose | Requirements | Failure Mode If Missing or Broken |
| :--- | :--- | :--- | :--- |
| **Python Runtime** | Runs FastAPI backend & Streamlit frontend | Python `3.12+` (currently `3.14.6` in `venv/`) | Syntax/dependency mismatches if wrong interpreter is used outside `venv/` |
| **Python Packages** | App & AI SDK dependencies | `requirements.txt` (`google-genai`, `fastapi`, `chromadb`, `PyMuPDF`, `streamlit>=1.60`, `sqlalchemy`, `aiosqlite`, `sse-starlette`) | `ModuleNotFoundError` on startup; wrong `google-genai` version breaks `generate_content_stream` |
| **SQLite Database** | Stores `documents`, `chunks`, `chat_history` | Writable `data/documind.db` via `aiosqlite` | Backend startup or upload/chat persistence fails with `OperationalError` / permission error |
| **ChromaDB Local Storage** | Persistent vector index (`documind_chunks`, cosine HNSW) | Writable `data/chroma_db/` | Embedding upsert or similarity search fails |
| **Upload File Directory** | Stores raw uploaded PDF/DOCX/TXT/MD files | Writable `data/uploads/` (max `50 MB`/file) | Upload returns HTTP `500` when saving file |
| **Local Network Ports** | Backend HTTP/SSE & Frontend Web UI | `8000` (FastAPI) and `8501` (Streamlit), configurable via `PORT` / `BACKEND_URL` | `[WinError 10013]` / `[Errno 10048]` port conflict or permission block on Windows |

### C. Upcoming External Dependencies (Phase 3 & Phase 5)

| Dependency | Phase | Purpose | What to Check When Enabling |
| :--- | :--- | :--- | :--- |
| **`rank_bm25`** | Phase 3 | Sparse keyword search index (`bm25_index.py`) | Included in `requirements.txt`; must stay in sync with ChromaDB on upload/delete |
| **HuggingFace Hub + `sentence-transformers` + `torch`** | Phase 3 | Downloads & runs `cross-encoder/ms-marco-MiniLM-L-6-v2` on CPU | First run needs internet access to HuggingFace Hub (~90 MB model download) + sufficient CPU RAM |
| **RAGAS + `datasets`** | Phase 5 | Evaluates Faithfulness, Context Precision/Recall, Answer Relevance | Requires valid LLM/embedding judge access (watch Gemini free-tier rate limits during batch eval) |
| **Docker & Docker Compose** | Phase 5 | Multi-container deployment (`backend` + `frontend`) | Docker Desktop running, `.env` present, `./data` bind mount writable, port `8000`/`8501` free |

---

## 2. Environment Variables Checklist (`.env`)

Before verifying any deployment, confirm `.env` exists (never committed to git) and defines:
- `GEMINI_API_KEY` — valid Google AI Studio key (not `"your-key-here"`).
- `LLM_MODEL` — `gemini-3.5-flash-lite` (avoid retired `gemini-2.5-flash` and overloaded `gemini-3.6-flash`).
- `LLM_FALLBACK_MODELS` — optional JSON list fallback chain (defaults to `["gemini-3.1-flash-lite", "gemini-3-flash-preview"]`).
- `LLM_TIMEOUT_SECONDS` — per-attempt timeout in seconds (defaults to `30`).
- `EMBEDDING_MODEL` — `gemini-embedding-001`.
- `BACKEND_URL` — `http://localhost:8000` locally, or `http://backend:8000` inside `docker-compose.yml`.

---

## 3. Standard Post-Deployment Verification Checklist

Run this checklist after merging into **`dev`**, **`staging`**, or **`main`**:

1. **Backend Startup & Health**
   - [ ] Start FastAPI (`venv\Scripts\uvicorn.exe app.main:app --port 8000`).
   - [ ] Verify startup logs show `Data directories ready`, `Database initialized`, and `Gemini API connected`.
   - [ ] Hit `GET http://localhost:8000/health` → confirm HTTP `200`, `"status": "healthy"`, `"gemini_api": "connected"`, `"database": "connected"`.
2. **Frontend Startup & UI Integrity**
   - [ ] Start Streamlit (`venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501`).
   - [ ] Open `http://localhost:8501` → verify sidebar shows green `● Connected` for Gemini API and Database.
   - [ ] Verify Material Symbols icons render cleanly (no `keyboard_double` or `uploadpload` text artifacts).
3. **Document Ingestion & Deletion Smoke Test**
   - [ ] Upload a sample PDF/DOCX/TXT/MD file → verify `READY` badge appears, `page_count > 0`, `chunk_count > 0`, and `/health` `documents_count` / `chunks_count` increment.
   - [ ] Confirm long filenames truncate cleanly without clipping the `READY` pill.
   - [ ] Delete the test document → verify removal from UI, `data/uploads/`, SQLite, and ChromaDB (`/health` counts decrement).
4. **RAG Query & Streaming SSE Smoke Test**
   - [ ] Ask a question grounded in an uploaded document → verify welcome card disappears immediately upon submit.
   - [ ] Confirm tokens stream smoothly (`▌` cursor), `[1]` / `[2]` citations appear, and expandable `Sources` cards show the matching document name, page number, and chunk text.
   - [ ] Ask a follow-up question in the same chat → confirm SQLite conversation continuity works.
5. **Automated Test Suite**
   - [ ] `venv\Scripts\pytest.exe tests/test_ingestion.py -v` passes all unit tests.
   - [ ] `venv\Scripts\pytest.exe tests/test_e2e.py -v` passes end-to-end verification against running backend.

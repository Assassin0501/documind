# Feature Release Specification: Phases 3–5 Complete (6-Layer RAG, Citations, Evaluation & GitHub Pages Hub)

- **Branch:** `feature/phase-3-to-5-complete` → `dev` → `staging` → `main`
- **Date:** `2026-12-22`
- **Target Phase:** `Phases 3, 4 & 5`
- **Status:** `Ready for PR to dev`

---

## 1. Feature Specification
- **Goal:** Complete the full 6-layer DocuMind RAG pipeline (Phase 3), upgrade citation inspection & persistent chat management (Phase 4), implement end-to-end RAG evaluation with dashboard charts (Phase 5), and ship a static GitHub Pages portfolio landing page (`docs/index.html`).
- **User-Facing Behavior:**
  - Sidebar **Retrieval pipeline** expander lets users toggle `HyDE query rewriting` and `CPU cross-encoder reranker` live.
  - Each answer displays a compact **pipeline trace strip** (`HyDE`, `Dense`, `BM25`, `RRF`, `Reranked`), `Cited` vs `Retrieved` pills, and highlighted excerpts inside both inline expanders and the new **Sources** tab.
  - Sidebar **Recent chats** lets users reload or delete previous SQLite conversations.
  - **Evaluation** tab triggers `POST /api/eval/run`, displays 4 KPI cards (`Faithfulness`, `Context Precision`, `Context Recall`, `Answer Relevance`), bar/trend charts, and per-query breakdowns.
  - `docs/index.html` provides a zero-secret GitHub Pages portfolio hub ready to point at a hosted Hugging Face Space / Cloud Run / Oracle Cloud demo.
- **Acceptance Criteria:**
  - [x] BM25 sparse index stays synced across startup hydration, document upload, and document delete.
  - [x] HyDE rewrites dense search queries with timeout/429 fallback to raw query; BM25 always searches the raw query.
  - [x] RRF (`RRF_K=60`) fuses dense + sparse candidate lists; local CPU cross-encoder reranks top-20 → top-5 with graceful fallback.
  - [x] `POST /api/eval/run` and `GET /api/eval/results` compute/persist/return evaluation summaries and run history.
  - [x] `GET /api/chat/conversations` lists persisted conversations for UI restore/delete.

---

## 2. Files Created / Changed & Why

| File Path | Change Type | Why It Changed |
| :--- | :--- | :--- |
| `app/config.py` | Modified | Added `ENABLE_HYDE`, `HYDE_TIMEOUT_SECONDS`, `ENABLE_RERANKER` |
| `app/core/bm25_index.py` | Modified | Implemented thread-safe Okapi BM25 index with code-preserving tokenizer & SQLite startup hydration |
| `app/core/query_transform.py` | Modified | Implemented async HyDE query rewriting with fallback chain & timeout |
| `app/core/retriever.py` | Modified | Implemented `HybridRetriever` merging ChromaDB dense + BM25 sparse via RRF (`k=60`) |
| `app/core/reranker.py` | Modified | Implemented lazy CPU `CrossEncoder` (`ms-marco-MiniLM-L-6-v2`) with sigmoid normalization & fallback |
| `app/core/pipeline.py` | Modified | Wired full 6-layer pipeline, per-stage stats, and `cited_indices` source annotation |
| `app/api/routes_documents.py` | Modified | Syncs BM25 index on document upload and delete |
| `app/api/routes_chat.py` | Modified | Forwards `use_hyde`/`use_reranker`; added `GET /api/chat/conversations` |
| `app/api/routes_eval.py` | Modified | Implemented `POST /api/eval/run` and `GET /api/eval/results` (replacing 501 stubs) |
| `app/main.py` | Modified | Hydrates BM25 index on startup; exposes `bm25_chunks_count`, `hyde_enabled`, `reranker_enabled` in `/health` |
| `app/models/schemas.py` | Modified | Added retrieval override fields, `cited` flag, conversation summaries, `EvalRunRequest`, expanded `HealthResponse` |
| `app/utils/citation_mapper.py` | Modified | Added `cited_indices` annotation and XSS-safe `highlight_terms_html()` |
| `evaluation/eval_runner.py` | Modified | Built evaluation runner computing Faithfulness, Context Precision/Recall, Answer Relevance + JSON persistence |
| `frontend/components/citation_viewer.py` | Modified | Implemented `render_citation_panel()` with `Show cited sources only` toggle & term highlighting |
| `frontend/components/chat_interface.py` | Modified | Added pipeline trace strip, `Cited`/`Retrieved` counts, retrieval toggle passthrough |
| `frontend/components/eval_dashboard.py` | Modified | Replaced stub with interactive run form, KPI cards, bar/trend charts, and per-query table |
| `frontend/app.py`, `frontend/assets/styles.css` | Modified | Added **Sources** tab, **Retrieval pipeline** toggles, **Recent chats** switcher, updated v0.5.0 footer & CSS chips |
| `docs/index.html` | Added | Static GitHub Pages portfolio landing page with configurable live demo & `/health` status dot |
| `docs/documind_architecture.drawio`, `README.md` | Modified | Updated architecture diagram to reflect active Phases 3–5 and refreshed README |
| `tests/test_retriever.py`, `tests/test_reranker.py`, `tests/test_pipeline.py` | Added | Unit tests for BM25, RRF, CPU reranker fallback, HyDE, 6-layer pipeline, eval runner, and API routes |

---

## 3. Impacted Modules & Blast Radius

| Module / Layer | How It Is Impacted | Risk Level | Regression Notes |
| :--- | :--- | :--- | :--- |
| **Retrieval (`bm25_index`, `retriever`, `reranker`, `query_transform`)** | Replaces Phase 2 dense-only search with 6-layer flow | High | Verify exact code matches, fallback paths, and upload/delete sync |
| **Chat & Eval APIs** | Adds optional request fields, `retrieval_stats`, `/conversations`, live `/eval/*` | Medium | Backwards-compatible defaults for existing clients |
| **Frontend (`app.py`, `chat_interface`, `citation_viewer`, `eval_dashboard`)** | Adds 3rd tab (`Sources`), sidebar toggles & history, live Eval tab | Medium | Verify clean empty states & zero console errors |

---

## 4. External Dependencies & Verification Prerequisites

- Existing `.env` (`GEMINI_API_KEY`, `LLM_MODEL=gemini-3.5-flash-lite`, `EMBEDDING_MODEL=gemini-embedding-001`).
- Newly installed Python packages in `venv/`:
  - `torch==2.16.0+cpu` (installed from `https://download.pytorch.org/whl/cpu`)
  - `sentence-transformers==6.3.0`
  - `rank-bm25==0.2.2`
- First run of `Reranker` requires internet access to HuggingFace Hub (~90 MB download for `cross-encoder/ms-marco-MiniLM-L-6-v2`, cached locally thereafter).
- Optional: `ragas` is not forcibly installed into Python 3.14 `venv/` to avoid dependency conflicts; `eval_runner.py` uses a built-in Gemini judge + embedding cosine evaluator cleanly out of the box.

---

## 5. Automated Checks Run
- `venv\Scripts\pytest.exe tests\test_ingestion.py tests\test_generator_qa.py tests\test_retriever.py tests\test_reranker.py tests\test_pipeline.py -v`: **`45/45` passed** (`5.07s`).
- Streamlit `AppTest` (`-W error::DeprecationWarning`): 3-tab UI (`Chat`, `Sources`, `Evaluation`) + toggles + history + eval dashboard + streaming SSE passed.
- Live 6-layer E2E QA (`run_phase35_e2e.py`):
  - `/health` v0.5.0 verified (`bm25_chunks_count`, `hyde_enabled`, `reranker_enabled`).
  - Multi-format upload (`.pdf` + `.txt`) synced SQLite + ChromaDB + BM25 (`2 docs, 3 chunks`).
  - Full 6-layer stream (`HyDE=True`, `dense_hits=3`, `bm25_hits=3` in `0.7ms`, `rrf_count=3`, CPU `ms-marco-MiniLM-L-6-v2` reranker, `cited: [1, 2]`).
  - `GET /api/chat/conversations` listed persisted chat.
  - `POST /api/eval/run` + `GET /api/eval/results`: `F=1.0`, `P=1.0`, `R=1.0`, `AR=0.8618`.
  - Strict cleanup across `data/uploads/`, SQLite, ChromaDB, and BM25 verified back to `0`.
- `docs/documind_architecture.drawio`: regenerated and XML-validated (`79 cells`).

---

## 6. Post-Deployment Verification Checklist (`dev`)
- [ ] `GET http://localhost:8000/health` returns `200`, `bm25_chunks_count` matching `chunks_count`, `hyde_enabled: true`, `reranker_enabled: true`.
- [ ] Upload PDF containing an exact code (e.g., `HELIOS-772`) → verify `BM25` hits > 0 and reranker promotes relevant chunk to `[1]`/`[2]`.
- [ ] Confirm **Sources** tab filters `Show cited sources only` and highlights query terms safely.
- [ ] Confirm **Recent chats** reloads and deletes persisted conversations cleanly.
- [ ] Run an evaluation in **Evaluation** tab → verify KPI cards, bar chart, and JSON file written under `evaluation/results/`.
- [ ] Delete test docs → verify SQLite, ChromaDB, `data/uploads/`, and **BM25** all return cleanly to baseline.

---

## 7. Rollback Plan
- Revert the merge commit on `dev` with `git revert -m 1 <merge-commit>`, or disable individual layers immediately via `.env` (`ENABLE_HYDE=false`, `ENABLE_RERANKER=false`).

# 🧠 DocuMind — Enterprise RAG Copilot

> **Production-grade Retrieval-Augmented Generation system** with a 6-layer advanced pipeline, powered by Google Gemini AI (free tier).

[![Python 3.12+](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.40+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Gemini](https://img.shields.io/badge/Gemini_2.0_Flash-4285F4?logo=google&logoColor=white)](https://ai.google.dev)

---

## ✨ Features

### Implemented
- [x] **Document Ingestion** — Upload PDF, DOCX, TXT, Markdown files
- [x] **Semantic Chunking** — Token-aware chunking (512 tokens, 50 overlap) with sentence boundaries
- [x] **Gemini Embeddings** — 3072-dim embeddings via `gemini-embedding-001` (free tier)
- [x] **ChromaDB Vector Store** — Persistent local vector database with cosine similarity
- [x] **Naive RAG Pipeline** — Query → Embed → Vector Search → Generate
- [x] **Streaming Responses** — SSE-based streaming with typewriter effect
- [x] **Inline Citations** — `[1]`, `[2]` markers pointing to exact source chunks
- [x] **Citation Viewer** — Expandable source cards with document name, page number, relevance score
- [x] **Chat History** — Conversation persistence in SQLite with context continuity
- [x] **Premium Dark UI** — Glassmorphism design with gradient accents and micro-animations
- [x] **API Health Dashboard** — Real-time status for Gemini API, database, and knowledge base
- [x] **Document Management** — Upload, list, and delete documents with full cleanup (DB + ChromaDB)
- [x] **Docker Support** — Dockerfile + Docker Compose for containerized deployment

### Coming Soon
- [ ] **BM25 Keyword Search** — Sparse retrieval for exact keyword matching (Phase 3)
- [ ] **Hybrid Retrieval + RRF** — Reciprocal Rank Fusion merging semantic + BM25 (Phase 3)
- [ ] **Cross-Encoder Reranking** — Local CPU reranker for precision (Phase 3)
- [ ] **HyDE Query Transformation** — Hypothetical Document Embeddings (Phase 3)
- [ ] **Advanced Citation Mapping** — Click-to-highlight source text (Phase 4)
- [ ] **RAGAS Evaluation** — Faithfulness, Context Precision/Recall, Answer Relevance (Phase 5)
- [ ] **Evaluation Dashboard** — Visual metrics and comparison charts (Phase 5)

---

## 🏗️ Architecture

DocuMind implements a **6-layer advanced RAG pipeline** — far beyond naive vector search:

```
┌─────────────────────────────────────────────────────────────┐
│  1. INGESTION                                    ✅ Phase 1 │
│  PDF/DOCX/TXT/MD → Semantic Chunking → Embeddings → Store   │
├─────────────────────────────────────────────────────────────┤
│  2. QUERY PROCESSING                             🔜 Phase 3 │
│  User Query → HyDE (Hypothetical Document Embeddings)        │
├─────────────────────────────────────────────────────────────┤
│  3. HYBRID RETRIEVAL                             🔜 Phase 3 │
│  Semantic Search (ChromaDB) + BM25 Keyword Search            │
├─────────────────────────────────────────────────────────────┤
│  4. FUSION                                       🔜 Phase 3 │
│  Reciprocal Rank Fusion (RRF) merges both result sets        │
├─────────────────────────────────────────────────────────────┤
│  5. RERANKING                                    🔜 Phase 3 │
│  Cross-Encoder re-scores top-20 → returns top-5 (local CPU) │
├─────────────────────────────────────────────────────────────┤
│  6. GENERATION                                   ✅ Phase 2 │
│  Gemini 2.0 Flash → Streaming answer with [1][2] citations  │
└─────────────────────────────────────────────────────────────┘
```

## ⚡ Tech Stack

| Component | Technology | Status |
|-----------|-----------|--------|
| **Backend** | FastAPI (async, streaming SSE) | ✅ |
| **Frontend** | Streamlit (premium dark theme) | ✅ |
| **LLM** | Gemini 2.0 Flash (free tier) | ✅ |
| **Embeddings** | gemini-embedding-001 (3072-dim) | ✅ |
| **Vector DB** | ChromaDB (persistent, local) | ✅ |
| **Sparse Search** | BM25 (rank_bm25) | 🔜 Phase 3 |
| **Reranker** | cross-encoder/ms-marco-MiniLM-L-6-v2 (CPU) | 🔜 Phase 3 |
| **Evaluation** | RAGAS framework | 🔜 Phase 5 |
| **Database** | SQLite via SQLAlchemy (async) | ✅ |
| **Container** | Docker + Docker Compose | ✅ |

## 🚀 Quick Start

### Prerequisites
- Python 3.12+
- [Gemini API Key](https://aistudio.google.com/apikey) (free tier)

### Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/documind.git
cd documind

# Create virtual environment
python -m venv venv
venv\Scripts\activate    # Windows
# source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt

# Configure API key
copy .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### Run

```bash
# Terminal 1 — Start the backend
uvicorn app.main:app --reload --port 8000

# Terminal 2 — Start the frontend
streamlit run frontend/app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### Usage Flow

1. **Upload documents** — Use the sidebar to upload PDF, DOCX, TXT, or Markdown files
2. **Wait for processing** — Documents are parsed, chunked, and embedded automatically
3. **Ask questions** — Type your question in the chat input
4. **Get cited answers** — Receive streaming answers with `[1]`, `[2]` citations
5. **Explore sources** — Expand citation cards to see the exact source text

### Docker

```bash
docker-compose up --build
```

## 📁 Project Structure

```
documind/
├── app/                        # FastAPI backend
│   ├── api/                    # API route handlers
│   │   ├── routes_documents.py # Upload, list, delete docs
│   │   ├── routes_chat.py      # Query + streaming SSE
│   │   └── routes_eval.py      # RAGAS evaluation (Phase 5)
│   ├── core/                   # RAG pipeline modules
│   │   ├── ingestion.py        # Doc parsing + semantic chunking
│   │   ├── embeddings.py       # Gemini embedding generation
│   │   ├── vectorstore.py      # ChromaDB operations
│   │   ├── generator.py        # Gemini LLM generation
│   │   ├── pipeline.py         # End-to-end orchestrator
│   │   ├── bm25_index.py       # BM25 sparse search (Phase 3)
│   │   ├── retriever.py        # Hybrid retriever (Phase 3)
│   │   ├── reranker.py         # Cross-encoder (Phase 3)
│   │   └── query_transform.py  # HyDE (Phase 3)
│   ├── models/                 # DB models + Pydantic schemas
│   └── utils/                  # Text processing, citations
├── frontend/                   # Streamlit UI
│   ├── app.py                  # Main application
│   ├── components/             # UI components
│   └── assets/styles.css       # Premium dark theme CSS
├── evaluation/                 # RAGAS evaluation (Phase 5)
├── data/                       # Uploads, ChromaDB, SQLite
└── tests/                      # Test suite (29 tests)
```

## 📋 Phase Changelog

### Phase 1 — Foundation ✅
- Project scaffolding with 44 files
- FastAPI backend with health check and CORS
- Document upload, parsing (PDF/DOCX/TXT/MD), and semantic chunking
- SQLAlchemy models (Document, Chunk, ChatHistory)
- Streamlit frontend with premium glassmorphism dark theme
- 29 unit tests for ingestion pipeline

### Phase 2 — Core RAG Pipeline ✅
- Gemini embedding generation on document upload
- ChromaDB persistent vector store integration
- Naive RAG pipeline: embed query → vector search → Gemini Flash generation
- Streaming SSE responses with typewriter effect
- Inline citation generation with `[1]`, `[2]` markers
- Chat conversation history with context continuity
- New Chat button and conversation management
- Updated documentation with feature tracking

### Phase 3 — Advanced Retrieval (Coming)
- BM25 keyword search
- Hybrid retrieval (semantic + BM25)
- Reciprocal Rank Fusion (RRF)
- Cross-encoder reranking (local CPU)
- HyDE query transformation

### Phase 4 — Citations & Polish (Coming)
- Advanced citation mapping with click-to-highlight
- Citation viewer panel improvements
- Document management UI enhancements

### Phase 5 — Evaluation & Production (Coming)
- RAGAS evaluation pipeline
- Evaluation dashboard with charts
- Production hardening

---

## 📝 License

MIT License — see [LICENSE](LICENSE) for details.

---

<p align="center">
  Built with 🧠 by Arya · Powered by Google Gemini AI
</p>

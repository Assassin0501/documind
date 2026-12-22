"""
DocuMind — Streamlit Frontend Application
===========================================
Enterprise dark-themed 6-layer RAG Copilot interface with:
- Native theming + preserved Material Symbols icons
- Glassmorphism sidebar with document management, retrieval toggles & chat history
- Real-time async SSE streaming chat with inline citations & pipeline trace
- Interactive Sources inspector panel & Phase 5 Evaluation dashboard
"""

from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

import requests
import streamlit as st

# ── Ensure project root is on path ─────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# ── Page Configuration (MUST be first Streamlit call) ──────────────────────
st.set_page_config(
    page_title="DocuMind — RAG Copilot",
    page_icon=":material/psychology:",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "About": (
            "**DocuMind** — Enterprise RAG Copilot\n\n"
            "6-layer advanced RAG pipeline powered by Google Gemini.\n\n"
            "Built by Arya for data science portfolio."
        ),
    },
)

# ── Load Custom CSS (Inter font loaded natively in .streamlit/config.toml) ─
css_path = Path(__file__).parent / "assets" / "styles.css"
if css_path.exists():
    st.html(f"<style>{css_path.read_text(encoding='utf-8')}</style>")

# ── Import Components ──────────────────────────────────────────────────────
from frontend.components.chat_interface import (
    render_chat_input,
    render_chat_interface,
    render_chat_message,
    stream_response,
)
from frontend.components.citation_viewer import render_citation_panel
from frontend.components.document_manager import (
    render_document_list,
    render_document_uploader,
)
from frontend.components.eval_dashboard import render_eval_dashboard

# ── Backend Connection ─────────────────────────────────────────────────────
BACKEND_URL = os.environ.get("BACKEND_URL", "http://localhost:8000")


def check_backend_health() -> dict | None:
    """Check backend health and return status dict."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=5)
        if response.status_code == 200:
            return response.json()
    except Exception:
        return None
    return None


def _fetch_conversations(limit: int = 8) -> list[dict]:
    """Fetch recent saved conversations from SQLite via FastAPI."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/chat/conversations", params={"limit": limit}, timeout=5)
        if response.status_code == 200:
            return response.json().get("conversations", [])
    except Exception:
        return []
    return []


def _load_conversation(conv_id: str) -> None:
    """Restore a saved conversation's messages into session state."""
    try:
        response = requests.get(f"{BACKEND_URL}/api/chat/history/{conv_id}", timeout=10)
        if response.status_code == 200:
            data = response.json()
            st.session_state.conversation_id = conv_id
            st.session_state.messages = [
                {
                    "role": m["role"],
                    "content": m["content"],
                    "sources": m.get("sources", []),
                }
                for m in data.get("messages", [])
            ]
    except Exception as exc:
        st.error(f"Could not load conversation: {exc}", icon=":material/error:")


def _delete_conversation(conv_id: str) -> None:
    """Delete a saved conversation from SQLite via FastAPI."""
    try:
        requests.delete(f"{BACKEND_URL}/api/chat/history/{conv_id}", timeout=10)
        if st.session_state.conversation_id == conv_id:
            st.session_state.messages = []
            st.session_state.conversation_id = str(uuid.uuid4())
    except Exception as exc:
        st.error(f"Could not delete conversation: {exc}", icon=":material/error:")


# ── Session State Init ─────────────────────────────────────────────────────
st.session_state.setdefault("messages", [])
st.session_state.setdefault("conversation_id", str(uuid.uuid4()))
st.session_state.setdefault("backend_online", False)
st.session_state.setdefault("use_hyde", True)
st.session_state.setdefault("use_reranker", True)


# ============================================================================
# SIDEBAR
# ============================================================================
with st.sidebar:
    # ── Logo ────────────────────────────────────────────────────────────
    st.markdown(
        """
        <div style="padding: 0.5rem 0 0.25rem 0;">
            <div class="documind-logo">DocuMind</div>
            <div class="documind-subtitle">6-Layer RAG Copilot</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── API Status ──────────────────────────────────────────────────────
    health = check_backend_health()
    st.session_state.backend_online = health is not None

    if health is None:
        st.markdown(
            """
            <div style="
                background: rgba(239, 68, 68, 0.1);
                border: 1px solid rgba(239, 68, 68, 0.3);
                border-radius: 8px;
                padding: 0.75rem;
                margin-bottom: 1rem;
            ">
                <div style="display: flex; align-items: center; gap: 0.5rem;">
                    <span style="color: #f87171;">⚠️</span>
                    <span style="color: #f87171; font-size: 0.85rem; font-weight: 600;">Backend Offline</span>
                </div>
                <p style="color: #9090a8; font-size: 0.75rem; margin: 0.5rem 0 0 0; line-height: 1.4;">
                    Start the server:<br>
                    <code style="color: #a78bfa;">uvicorn app.main:app --reload</code>
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        gemini_status = health.get("gemini_api", "unchecked")
        db_status = health.get("database", "unchecked")
        docs_count = health.get("documents_count", 0)
        chunks_count = health.get("chunks_count", 0)

        if gemini_status == "connected":
            gemini_html = '<span style="color: #34d399;">● Connected</span>'
        elif gemini_status == "missing_key":
            gemini_html = '<span style="color: #fbbf24;">● Missing Key</span>'
        else:
            gemini_html = '<span style="color: #f87171;">● Error</span>'

        db_html = (
            '<span style="color: #34d399;">● Connected</span>'
            if db_status == "connected"
            else '<span style="color: #f87171;">● Error</span>'
        )

        st.markdown(
            f"""
            <div style="
                background: rgba(255, 255, 255, 0.03);
                border: 1px solid rgba(255, 255, 255, 0.06);
                border-radius: 10px;
                padding: 0.75rem;
                margin-bottom: 1rem;
                font-size: 0.8rem;
            ">
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.35rem;">
                    <span style="color: #9090a8;">Gemini API</span>
                    {gemini_html}
                </div>
                <div style="display: flex; justify-content: space-between; margin-bottom: 0.35rem;">
                    <span style="color: #9090a8;">Database</span>
                    {db_html}
                </div>
                <div style="display: flex; justify-content: space-between;">
                    <span style="color: #9090a8;">Knowledge Base</span>
                    <span style="color: #e8e8f0;">{docs_count} {'doc' if docs_count == 1 else 'docs'} · {chunks_count} {'chunk' if chunks_count == 1 else 'chunks'}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── New Chat Button ─────────────────────────────────────────────────
    if st.button(
        "New chat",
        key="new_chat_btn",
        type="primary",
        icon=":material/add_comment:",
        width="stretch",
    ):
        st.session_state.messages = []
        st.session_state.conversation_id = str(uuid.uuid4())
        st.rerun()

    # ── Retrieval Controls (Phase 3 live comparison) ────────────────────
    with st.expander("Retrieval pipeline", icon=":material/tune:", expanded=False):
        st.session_state.use_hyde = st.toggle(
            "HyDE query rewriting",
            value=st.session_state.use_hyde,
            key="toggle_hyde",
            help="Generates a hypothetical passage before vector search (falls back cleanly on timeout/429).",
        )
        st.session_state.use_reranker = st.toggle(
            "CPU cross-encoder reranker",
            value=st.session_state.use_reranker,
            key="toggle_reranker",
            help="Re-scores top-20 hybrid RRF candidates locally with ms-marco-MiniLM-L-6-v2.",
        )

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Document Upload ─────────────────────────────────────────────────
    st.markdown(
        '<p style="color: #e8e8f0; font-weight: 600; font-size: 0.9rem; margin-bottom: 0.5rem;">'
        'Upload documents</p>',
        unsafe_allow_html=True,
    )
    render_document_uploader()

    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)

    # ── Document List ───────────────────────────────────────────────────
    st.markdown(
        '<p style="color: #e8e8f0; font-weight: 600; font-size: 0.9rem; margin-bottom: 0.5rem;">'
        'Knowledge base</p>',
        unsafe_allow_html=True,
    )
    render_document_list()

    # ── Recent Chats (Phase 4 persistence) ──────────────────────────────
    if st.session_state.backend_online:
        saved_convs = _fetch_conversations(limit=6)
        if saved_convs:
            st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
            with st.expander("Recent chats", icon=":material/history:", expanded=False):
                for conv in saved_convs:
                    cid = conv["conversation_id"]
                    label = conv.get("title", "Conversation")
                    col_open, col_del = st.columns([4, 1], vertical_alignment="center")
                    with col_open:
                        if st.button(
                            label,
                            key=f"load_conv_{cid}",
                            width="stretch",
                            help=f"{conv.get('message_count', 0)} messages",
                        ):
                            _load_conversation(cid)
                            st.rerun()
                    with col_del:
                        if st.button(
                            "",
                            key=f"del_conv_{cid}",
                            icon=":material/delete:",
                            help="Delete conversation",
                        ):
                            _delete_conversation(cid)
                            st.rerun()

    # ── Footer ──────────────────────────────────────────────────────────
    st.markdown('<div class="gradient-divider"></div>', unsafe_allow_html=True)
    active_model = (health or {}).get("llm_model") or ""
    if not active_model:
        try:
            from app.config import get_settings
            active_model = get_settings().LLM_MODEL
        except Exception:
            active_model = "Google Gemini"
    st.markdown(
        f"""
        <div style="text-align: center; padding: 0.25rem 0 0.5rem 0;">
            <p style="color: #5e5e76; font-size: 0.7rem; margin: 0;">
                DocuMind v0.5.0 · 6-Layer RAG
            </p>
            <p style="color: #5e5e76; font-size: 0.65rem; margin: 0.2rem 0 0 0;">
                Powered by {active_model}
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================================
# MAIN AREA
# ============================================================================
tab_chat, tab_sources, tab_eval = st.tabs([
    ":material/chat: Chat",
    ":material/menu_book: Sources",
    ":material/analytics: Evaluation",
])

# ── Chat Tab ───────────────────────────────────────────────────────────────
with tab_chat:
    # Reserve message area strictly ABOVE chat_input so new turns never render below the input box
    messages_container = st.container()
    query = render_chat_input()

    with messages_container:
        welcome_slot = render_chat_interface(show_welcome=not bool(query))

        if query:
            if not st.session_state.backend_online:
                st.error(
                    "**Backend is offline.** Start the server with: "
                    "`uvicorn app.main:app --reload --port 8000`",
                    icon=":material/error:",
                )
            else:
                if welcome_slot is not None:
                    welcome_slot.empty()

                st.session_state.messages.append({"role": "user", "content": query})
                render_chat_message("user", query)

                result = stream_response(
                    backend_url=BACKEND_URL,
                    query=query,
                    conversation_id=st.session_state.conversation_id,
                    use_hyde=st.session_state.use_hyde,
                    use_reranker=st.session_state.use_reranker,
                )

                if result.get("answer") and not result.get("error"):
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "sources": result.get("sources", []),
                        "retrieval_stats": result.get("retrieval_stats"),
                    })

                if result.get("conversation_id"):
                    st.session_state.conversation_id = result["conversation_id"]

# ── Sources Inspector Tab (Phase 4) ────────────────────────────────────────
with tab_sources:
    render_citation_panel(st.session_state.messages)

# ── Evaluation Tab (Phase 5) ───────────────────────────────────────────────
with tab_eval:
    render_eval_dashboard()

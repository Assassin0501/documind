"""
DocuMind — Chat Interface Component
=====================================
Renders the chat conversation UI with native streaming SSE support,
pipeline trace badges, highlighted citation cards, and clear error states.
"""

from __future__ import annotations

import html
import json
from typing import Dict, List, Optional

import requests
import streamlit as st

from frontend.components.citation_viewer import render_citation_cards


def _render_pipeline_stats(stats: Optional[Dict]):
    """Render a compact trace strip summarizing the 6-layer RAG execution."""
    if not stats:
        return
    parts = []
    if stats.get("hyde_enabled"):
        state = "on" if stats.get("hyde_used") else "fallback"
        parts.append(f"HyDE: {state}")
    parts.append(f"Dense: {stats.get('dense_hits', 0)}")
    parts.append(f"BM25: {stats.get('bm25_hits', 0)}")
    parts.append(f"RRF: {stats.get('rrf_count', 0)}")
    if stats.get("reranker_enabled"):
        parts.append(f"Reranked: {stats.get('final_chunks', 0)}")
    chips = "".join(f'<span class="pipeline-chip">{html.escape(p)}</span>' for p in parts)
    st.markdown(f'<div class="pipeline-strip">{chips}</div>', unsafe_allow_html=True)


def render_chat_message(
    role: str,
    content: str,
    sources: Optional[List[Dict]] = None,
    query: str = "",
    retrieval_stats: Optional[Dict] = None,
):
    """Render a single chat message with optional pipeline trace & citations."""
    avatar = ":material/person:" if role == "user" else ":material/psychology:"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)
        if retrieval_stats and role == "assistant":
            _render_pipeline_stats(retrieval_stats)
        if sources:
            _render_inline_citations(sources, query=query)


def _render_inline_citations(sources: List[Dict], query: str = ""):
    """Render expandable citation cards inline after an assistant message."""
    if not sources:
        return

    cited_count = sum(1 for s in sources if s.get("cited", True))
    label = (
        f"{cited_count} cited · {len(sources)} total sources"
        if cited_count != len(sources)
        else f"{len(sources)} Sources"
    )
    with st.expander(label, icon=":material/attach_file:", expanded=False):
        render_citation_cards(sources, query=query, show_header=False)


def stream_response(
    backend_url: str,
    query: str,
    conversation_id: Optional[str] = None,
    use_hyde: Optional[bool] = None,
    use_reranker: Optional[bool] = None,
) -> Dict:
    """
    Send a streaming query to the backend and render tokens in real-time.

    Never leaves an empty assistant bubble on timeouts, silent disconnects,
    or backend error events.
    """
    full_answer = ""
    sources: List[Dict] = []
    conv_id = conversation_id
    retrieval_stats: Optional[Dict] = None
    had_error = False
    error_message = ""

    payload: Dict = {"query": query, "conversation_id": conversation_id}
    if use_hyde is not None:
        payload["use_hyde"] = use_hyde
    if use_reranker is not None:
        payload["use_reranker"] = use_reranker

    with st.chat_message("assistant", avatar=":material/psychology:"):
        message_placeholder = st.empty()
        trace_container = st.container()
        sources_container = st.container()

        try:
            with requests.post(
                f"{backend_url}/api/chat/stream",
                json=payload,
                stream=True,
                timeout=(10, 90),
            ) as response:
                if response.status_code != 200:
                    had_error = True
                    error_message = f"Backend returned HTTP {response.status_code}."
                    message_placeholder.error(error_message, icon=":material/error:")
                else:
                    for line in response.iter_lines(decode_unicode=True):
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str:
                            continue

                        try:
                            event_data = json.loads(data_str)
                        except json.JSONDecodeError:
                            continue

                        event_type = event_data.get("event", "")

                        if event_type == "sources":
                            sources = event_data.get("data", [])
                            conv_id = event_data.get("conversation_id", conv_id)
                            retrieval_stats = event_data.get("retrieval_stats")

                        elif event_type == "token":
                            token = event_data.get("data", "")
                            full_answer += token
                            message_placeholder.markdown(full_answer + "▌")

                        elif event_type == "done":
                            if event_data.get("sources"):
                                sources = event_data["sources"]
                            if event_data.get("retrieval_stats"):
                                retrieval_stats = event_data["retrieval_stats"]
                            if full_answer:
                                message_placeholder.markdown(full_answer)

                        elif event_type == "error":
                            had_error = True
                            error_message = str(event_data.get("data", "Unknown error"))
                            if full_answer:
                                message_placeholder.markdown(full_answer)
                                st.error(f"Stream interrupted: {error_message}", icon=":material/error:")
                            else:
                                message_placeholder.error(f"Generation error: {error_message}", icon=":material/error:")

                    if not had_error:
                        if full_answer.strip():
                            message_placeholder.markdown(full_answer)
                        else:
                            had_error = True
                            error_message = "No response was received from the model. Please try again."
                            message_placeholder.warning(error_message, icon=":material/warning:")

                    if retrieval_stats and not had_error:
                        with trace_container:
                            _render_pipeline_stats(retrieval_stats)

                    if sources:
                        with sources_container:
                            _render_inline_citations(sources, query=query)

        except requests.ConnectionError:
            had_error = True
            error_message = "Cannot connect to the backend. Please ensure FastAPI is running on port 8000."
            message_placeholder.error(error_message, icon=":material/error:")
        except requests.Timeout:
            had_error = True
            error_message = "Request timed out while waiting for the model. Please try again."
            message_placeholder.error(error_message, icon=":material/error:")
        except Exception as e:
            had_error = True
            error_message = f"An error occurred: {e}"
            message_placeholder.error(error_message, icon=":material/error:")

    return {
        "answer": full_answer,
        "sources": sources,
        "conversation_id": conv_id or "",
        "retrieval_stats": retrieval_stats,
        "error": had_error,
        "error_message": error_message,
    }


def render_chat_interface(show_welcome: bool = True):
    """Render chat history or return a clearable placeholder holding the welcome card."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    msgs = st.session_state.messages
    for idx, msg in enumerate(msgs):
        prev_query = ""
        if msg["role"] == "assistant" and idx > 0 and msgs[idx - 1]["role"] == "user":
            prev_query = msgs[idx - 1]["content"]
        render_chat_message(
            msg["role"],
            msg["content"],
            msg.get("sources"),
            query=prev_query,
            retrieval_stats=msg.get("retrieval_stats"),
        )

    if show_welcome and not msgs:
        welcome_slot = st.empty()
        with welcome_slot.container():
            st.markdown(
                """
                <div class="glass-card animate-fade-in" style="text-align: center; padding: 3rem 2rem;">
                    <div style="font-size: 3rem; margin-bottom: 1rem;">🧠</div>
                    <h3 style="
                        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        -webkit-background-clip: text;
                        -webkit-text-fill-color: transparent;
                        font-size: 1.5rem;
                        margin-bottom: 0.75rem;
                    ">Welcome to DocuMind</h3>
                    <p style="color: #9090a8; max-width: 520px; margin: 0 auto; line-height: 1.6;">
                        Upload documents in the sidebar, then ask questions here.
                        DocuMind combines HyDE, ChromaDB vector search, BM25 keyword search,
                        RRF fusion, and local CPU cross-encoder reranking with cited answers.
                    </p>
                    <div style="margin-top: 1.5rem; display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap;">
                        <span style="background: rgba(124, 58, 237, 0.1); border: 1px solid rgba(124, 58, 237, 0.2); border-radius: 999px; padding: 0.35rem 1rem; font-size: 0.8rem; color: #a78bfa;">PDF</span>
                        <span style="background: rgba(59, 130, 246, 0.1); border: 1px solid rgba(59, 130, 246, 0.2); border-radius: 999px; padding: 0.35rem 1rem; font-size: 0.8rem; color: #93c5fd;">DOCX</span>
                        <span style="background: rgba(20, 184, 166, 0.1); border: 1px solid rgba(20, 184, 166, 0.2); border-radius: 999px; padding: 0.35rem 1rem; font-size: 0.8rem; color: #5eead4;">TXT</span>
                        <span style="background: rgba(236, 72, 153, 0.1); border: 1px solid rgba(236, 72, 153, 0.2); border-radius: 999px; padding: 0.35rem 1rem; font-size: 0.8rem; color: #f9a8d4;">Markdown</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        return welcome_slot
    return None


def render_chat_input() -> Optional[str]:
    """Render the chat input box and return the submitted query."""
    return st.chat_input(
        placeholder="Ask a question about your documents...",
        key="chat_input",
        submit_mode="disable",
    )

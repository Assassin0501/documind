"""
DocuMind — Chat Interface Component
=====================================
Renders the chat conversation UI with streaming support,
message bubbles, citation cards, and input handling.
Uses Streamlit's native st.chat_message for proper layout.
"""

from __future__ import annotations

import html
import json
import requests
import streamlit as st
from typing import List, Dict, Optional


def render_chat_message(role: str, content: str, sources: Optional[List[Dict]] = None):
    """
    Render a single chat message using Streamlit's native chat_message.

    Args:
        role: "user" or "assistant"
        content: Message text content
        sources: Optional list of citation sources
    """
    avatar = ":material/person:" if role == "user" else ":material/psychology:"
    with st.chat_message(role, avatar=avatar):
        st.markdown(content)
        if sources:
            _render_inline_citations(sources)


def _truncate_snippet(text: str, max_chars: int = 420) -> str:
    """Truncate source text on a word boundary so codes/terms stay legible."""
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0]
    return (clipped if clipped else text[:max_chars]) + "..."


def _render_inline_citations(sources: List[Dict]):
    """Render citation cards inline after a message."""
    if not sources:
        return

    with st.expander(f"{len(sources)} Sources", icon=":material/attach_file:", expanded=False):
        for source in sources:
            idx = html.escape(str(source.get("index", "?")))
            doc_name = html.escape(str(source.get("document_name", "Unknown")))
            page = source.get("page_number")
            text = str(source.get("chunk_text", ""))
            score = source.get("relevance_score", 0)

            page_str = f" · Page {page}" if page else ""
            score_pct = f" · {score:.0%}" if score else ""
            display_text = html.escape(_truncate_snippet(text, 420))

            st.markdown(
                f"""
                <div class="citation-card">
                    <div style="display: flex; align-items: center; margin-bottom: 0.4rem;">
                        <span class="citation-index">{idx}</span>
                        <span style="font-weight: 600; color: #e8e8f0; font-size: 0.85rem;">
                            {doc_name}{page_str}{score_pct}
                        </span>
                    </div>
                    <div style="color: #9090a8; font-size: 0.8rem; line-height: 1.5;">
                        {display_text}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def stream_response(backend_url: str, query: str, conversation_id: Optional[str] = None) -> Dict:
    """
    Send a streaming query to the backend and render tokens in real-time.

    Never leaves an empty assistant bubble on timeouts, silent disconnects,
    or backend error events.

    Returns:
        Dict with 'answer', 'sources', 'conversation_id', and 'error'.
    """
    full_answer = ""
    sources = []
    conv_id = conversation_id
    had_error = False
    error_message = ""

    with st.chat_message("assistant", avatar=":material/psychology:"):
        message_placeholder = st.empty()
        sources_container = st.container()

        try:
            with requests.post(
                f"{backend_url}/api/chat/stream",
                json={
                    "query": query,
                    "conversation_id": conversation_id,
                },
                stream=True,
                timeout=(10, 60),
            ) as response:
                if response.status_code != 200:
                    had_error = True
                    error_message = f"Backend returned HTTP {response.status_code}."
                    message_placeholder.error(error_message, icon=":material/error:")
                else:
                    for line in response.iter_lines(decode_unicode=True):
                        if not line:
                            continue

                        if line.startswith("data:"):
                            data_str = line[5:].strip()
                        else:
                            continue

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

                        elif event_type == "token":
                            token = event_data.get("data", "")
                            full_answer += token
                            message_placeholder.markdown(full_answer + "▌")

                        elif event_type == "done":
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

                    if sources:
                        with sources_container:
                            _render_inline_citations(sources)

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
        "error": had_error,
        "error_message": error_message,
    }


def render_chat_interface(show_welcome: bool = True):
    """Render chat history or return a clearable placeholder holding the welcome card."""
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Display chat history
    for msg in st.session_state.messages:
        render_chat_message(msg["role"], msg["content"], msg.get("sources"))

    # Welcome message if no history (wrapped in st.empty so first query clears it cleanly)
    if show_welcome and not st.session_state.messages:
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
                    <p style="color: #9090a8; max-width: 500px; margin: 0 auto; line-height: 1.6;">
                        Upload documents in the sidebar, then ask questions here.
                        I'll find the most relevant information and cite my sources.
                    </p>
                    <div style="margin-top: 1.5rem; display: flex; gap: 0.75rem; justify-content: center; flex-wrap: wrap;">
                        <span style="
                            background: rgba(124, 58, 237, 0.1);
                            border: 1px solid rgba(124, 58, 237, 0.2);
                            border-radius: 999px;
                            padding: 0.35rem 1rem;
                            font-size: 0.8rem;
                            color: #a78bfa;
                        ">PDF</span>
                        <span style="
                            background: rgba(59, 130, 246, 0.1);
                            border: 1px solid rgba(59, 130, 246, 0.2);
                            border-radius: 999px;
                            padding: 0.35rem 1rem;
                            font-size: 0.8rem;
                            color: #93c5fd;
                        ">DOCX</span>
                        <span style="
                            background: rgba(20, 184, 166, 0.1);
                            border: 1px solid rgba(20, 184, 166, 0.2);
                            border-radius: 999px;
                            padding: 0.35rem 1rem;
                            font-size: 0.8rem;
                            color: #5eead4;
                        ">TXT</span>
                        <span style="
                            background: rgba(236, 72, 153, 0.1);
                            border: 1px solid rgba(236, 72, 153, 0.2);
                            border-radius: 999px;
                            padding: 0.35rem 1rem;
                            font-size: 0.8rem;
                            color: #f9a8d4;
                        ">Markdown</span>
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

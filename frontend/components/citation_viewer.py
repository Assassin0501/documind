"""
DocuMind — Citation Viewer Component (Phase 4)
================================================
Renders expandable citation cards with relevance scores, inline cited vs.
retrieved status pills, and safe query-term highlighting.
"""

from __future__ import annotations

import html
from typing import Dict, List, Optional

import streamlit as st

from app.utils.citation_mapper import highlight_terms_html


def _truncate_snippet(text: str, max_chars: int = 420) -> str:
    """Truncate source text on a word boundary so codes/terms stay legible."""
    if len(text) <= max_chars:
        return text
    clipped = text[:max_chars].rsplit(" ", 1)[0]
    return (clipped if clipped else text[:max_chars]) + "..."


def render_citation_cards(
    sources: List[Dict],
    query: str = "",
    show_header: bool = True,
    cited_only: bool = False,
):
    """Render citation source cards below an assistant message."""
    if not sources:
        return

    filtered = [s for s in sources if s.get("cited", True)] if cited_only else sources
    if not filtered:
        st.caption("No inline-cited sources matched this filter.")
        return

    if show_header:
        st.caption(f"{len(filtered)} source{'s' if len(filtered) != 1 else ''}")

    for source in filtered:
        idx = html.escape(str(source.get("index", "?")))
        doc_name = html.escape(str(source.get("document_name", "Unknown")))
        page = source.get("page_number")
        text = str(source.get("chunk_text", ""))
        score = float(source.get("relevance_score", 0) or 0)
        is_cited = bool(source.get("cited", True))

        page_str = f" · Page {page}" if page else ""
        score_pct = f" · {score:.0%}" if score else ""
        pill_html = (
            '<span class="cited-pill">Cited</span>'
            if is_cited
            else '<span class="retrieved-pill">Retrieved</span>'
        )
        snippet = _truncate_snippet(text, 420)
        highlighted_html = highlight_terms_html(snippet, query)

        st.markdown(
            f"""
            <div class="citation-card">
                <div style="display: flex; align-items: center; justify-content: space-between; gap: 0.5rem; margin-bottom: 0.4rem;">
                    <div style="display: flex; align-items: center; min-width: 0;">
                        <span class="citation-index">{idx}</span>
                        <span style="font-weight: 600; color: #e8e8f0; font-size: 0.85rem; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;" title="{doc_name}">
                            {doc_name}{page_str}{score_pct}
                        </span>
                    </div>
                    {pill_html}
                </div>
                <div style="color: #9090a8; font-size: 0.8rem; line-height: 1.5;">
                    {highlighted_html}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_citation_panel(messages: Optional[List[Dict]] = None):
    """Render an interactive citation inspector for the active conversation."""
    msgs = messages if messages is not None else st.session_state.get("messages", [])
    assistant_turns = [
        (i, m) for i, m in enumerate(msgs) if m.get("role") == "assistant" and m.get("sources")
    ]
    if not assistant_turns:
        st.caption("Sources cited in this conversation will appear here for side-by-side inspection.")
        return

    latest_idx, latest_msg = assistant_turns[-1]
    prev_query = ""
    if latest_idx > 0 and msgs[latest_idx - 1].get("role") == "user":
        prev_query = msgs[latest_idx - 1].get("content", "")

    cited_only = st.toggle("Show cited sources only", value=False, key="cit_panel_cited_only")
    render_citation_cards(
        latest_msg.get("sources", []),
        query=prev_query,
        show_header=True,
        cited_only=cited_only,
    )

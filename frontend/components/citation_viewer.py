"""
DocuMind — Citation Viewer Component
======================================
Renders expandable citation cards showing source text,
document name, page number, and relevance score.
Stub for Phase 1 — full implementation in Phase 4.
"""

from __future__ import annotations

import streamlit as st
from typing import List, Dict


def render_citation_cards(sources: List[Dict]):
    """
    Render citation source cards below an assistant message.

    Args:
        sources: List of citation dicts with keys:
            index, document_name, page_number, chunk_text, relevance_score
    """
    if not sources:
        return

    st.markdown(
        '<p style="color: #9090a8; font-size: 0.8rem; margin-top: 0.5rem;">📎 Sources</p>',
        unsafe_allow_html=True,
    )

    for source in sources:
        idx = source.get("index", "?")
        doc_name = source.get("document_name", "Unknown")
        page = source.get("page_number")
        text = source.get("chunk_text", "")
        score = source.get("relevance_score", 0)

        page_str = f" · Page {page}" if page else ""
        score_str = f" · {score:.0%}" if score else ""

        # Word-boundary truncation so codes/terms aren't clipped mid-word
        if len(text) > 420:
            clipped = text[:420].rsplit(" ", 1)[0]
            display_text = (clipped if clipped else text[:420]) + "..."
        else:
            display_text = text

        st.markdown(
            f"""
            <div class="citation-card">
                <div style="display: flex; align-items: center; margin-bottom: 0.4rem;">
                    <span class="citation-index">{idx}</span>
                    <span style="font-weight: 600; color: #e8e8f0; font-size: 0.85rem;">
                        {doc_name}{page_str}{score_str}
                    </span>
                </div>
                <div style="color: #9090a8; font-size: 0.8rem; line-height: 1.5;">
                    {display_text}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_citation_panel():
    """Render the citation panel — stub for Phase 4."""
    pass

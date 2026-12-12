"""
DocuMind — Evaluation Dashboard Component
===========================================
Renders evaluation metrics, charts, and comparison views.
Stub for Phase 1 — full implementation in Phase 5.
"""

from __future__ import annotations

import streamlit as st


def render_eval_dashboard():
    """Render the evaluation dashboard — stub for Phase 5."""
    st.markdown(
        """
        <div class="glass-card" style="text-align: center; padding: 3rem 2rem;">
            <div style="font-size: 2.5rem; margin-bottom: 1rem;">📊</div>
            <h3 style="color: #e8e8f0; margin-bottom: 0.75rem;">Evaluation Dashboard</h3>
            <p style="color: #9090a8; max-width: 400px; margin: 0 auto; line-height: 1.6;">
                RAGAS evaluation metrics will appear here in Phase 5.
                Track Faithfulness, Context Precision, Context Recall,
                and Answer Relevance scores.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

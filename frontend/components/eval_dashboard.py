"""
DocuMind — Evaluation Dashboard Component (Phase 5)
=====================================================
Interactive RAG evaluation UI with KPI metrics, Vega charts, run comparison,
and per-query inspection backed by `/api/eval/run` and `/api/eval/results`.
"""

from __future__ import annotations

import os
from typing import Optional

import requests
import streamlit as st


def _backend_url() -> str:
    return os.environ.get("BACKEND_URL", "http://localhost:8000")


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.1f}%" if val is not None else "—"


def render_eval_dashboard():
    """Render the interactive RAG evaluation dashboard."""
    backend_url = _backend_url()

    st.markdown(
        """
        <div style="margin-bottom: 1rem;">
            <h3 style="margin: 0; color: #e8e8f0;">RAG Evaluation Dashboard</h3>
            <p style="margin: 0.25rem 0 0 0; color: #9090a8; font-size: 0.9rem;">
                Measure Faithfulness, Context Precision, Context Recall, and Answer Relevance across your indexed knowledge base.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Run Evaluation Controls ─────────────────────────────────────────
    with st.expander("Run a new evaluation", icon=":material/play_arrow:", expanded=False):
        with st.form("eval_run_form", border=False):
            c1, c2, c3 = st.columns(3)
            with c1:
                use_hyde = st.checkbox("Enable HyDE", value=True, key="eval_hyde")
            with c2:
                use_reranker = st.checkbox("Enable CPU Reranker", value=True, key="eval_reranker")
            with c3:
                top_k = st.number_input("Top-K chunks", min_value=1, max_value=10, value=5, key="eval_topk")

            custom_queries_text = st.text_area(
                "Custom test queries (one per line, leave blank to use evaluation/test_queries.json)",
                placeholder="What is the main topic of this document?\nWhat are the key findings?",
                height=90,
                key="eval_custom_queries",
            )
            submitted = st.form_submit_button("Run evaluation", type="primary", icon=":material/science:")

        if submitted:
            payload = {"use_hyde": use_hyde, "use_reranker": use_reranker, "top_k": int(top_k)}
            lines = [ln.strip() for ln in custom_queries_text.splitlines() if ln.strip()]
            if lines:
                payload["queries"] = [{"query": ln} for ln in lines]
            with st.spinner("Running evaluation suite against live RAG pipeline..."):
                try:
                    resp = requests.post(f"{backend_url}/api/eval/run", json=payload, timeout=180)
                    if resp.status_code == 200:
                        st.success("Evaluation complete!", icon=":material/check_circle:")
                        st.rerun()
                    else:
                        detail = resp.json().get("detail", resp.text)
                        st.error(f"Evaluation failed: {detail}", icon=":material/error:")
                except Exception as exc:
                    st.error(f"Could not reach backend: {exc}", icon=":material/error:")

    # ── Fetch Saved Results ─────────────────────────────────────────────
    try:
        res = requests.get(f"{backend_url}/api/eval/results", timeout=10)
        if res.status_code != 200:
            st.warning(f"Backend returned HTTP {res.status_code} for evaluation results.")
            return
        data = res.json()
    except requests.ConnectionError:
        st.caption("Backend is offline. Start FastAPI on port 8000 to run or view evaluations.")
        return
    except Exception as exc:
        st.error(f"Failed to load evaluation results: {exc}", icon=":material/error:")
        return

    latest = data.get("latest")
    history = data.get("history", [])

    if not latest:
        st.markdown(
            """
            <div class="glass-card" style="text-align: center; padding: 2.5rem 1.5rem;">
                <h4 style="color: #e8e8f0; margin-bottom: 0.5rem;">No evaluation runs yet</h4>
                <p style="color: #9090a8; max-width: 440px; margin: 0 auto; line-height: 1.5;">
                    Upload at least one document in the sidebar, then expand
                    <strong>Run a new evaluation</strong> above to benchmark your pipeline.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # ── KPI Cards ───────────────────────────────────────────────────────
    st.caption(
        f"Latest run `{latest.get('run_id', '-')}` · Mode: **{latest.get('pipeline_mode', 'Hybrid')}** · "
        f"Queries: **{latest.get('total_queries', 0)}** · Engine: `{latest.get('engine', 'ragas')}`"
    )

    k1, k2, k3, k4 = st.columns(4)
    metrics = [
        (k1, "Faithfulness", latest.get("avg_faithfulness")),
        (k2, "Context Precision", latest.get("avg_context_precision")),
        (k3, "Context Recall", latest.get("avg_context_recall")),
        (k4, "Answer Relevance", latest.get("avg_answer_relevance")),
    ]
    for col, label, val in metrics:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-value">{_fmt_pct(val)}</div>
                    <div class="metric-label">{label}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.space("small")

    # ── Charts ──────────────────────────────────────────────────────────
    chart_left, chart_right = st.columns(2)
    with chart_left:
        st.subheader("Average metric scores")
        avg_rows = [
            {"Metric": "Faithfulness", "Score": latest.get("avg_faithfulness") or 0.0},
            {"Metric": "Context Precision", "Score": latest.get("avg_context_precision") or 0.0},
            {"Metric": "Context Recall", "Score": latest.get("avg_context_recall") or 0.0},
            {"Metric": "Answer Relevance", "Score": latest.get("avg_answer_relevance") or 0.0},
        ]
        st.bar_chart(avg_rows, x="Metric", y="Score", color="#7c3aed")

    with chart_right:
        st.subheader("Historical run trend")
        if len(history) >= 2:
            trend_rows = [
                {
                    "Run": str(h.get("run_id", ""))[:8],
                    "Faithfulness": h.get("avg_faithfulness") or 0.0,
                    "Precision": h.get("avg_context_precision") or 0.0,
                    "Recall": h.get("avg_context_recall") or 0.0,
                    "Relevance": h.get("avg_answer_relevance") or 0.0,
                }
                for h in history
            ]
            st.line_chart(trend_rows, x="Run")
        else:
            st.caption("Run at least two evaluations to compare performance trends over time.")

    # ── Per-Query Breakdown ─────────────────────────────────────────────
    st.subheader("Per-query results")
    results = latest.get("results", [])
    if results:
        table_rows = [
            {
                "Query": r.get("query", ""),
                "Faithfulness": r.get("faithfulness"),
                "Context Precision": r.get("context_precision"),
                "Context Recall": r.get("context_recall"),
                "Answer Relevance": r.get("answer_relevance"),
            }
            for r in results
        ]
        st.dataframe(table_rows, width="stretch", hide_index=True)

        for i, r in enumerate(results, start=1):
            with st.expander(f"Q{i}: {r.get('query', '')[:80]}", icon=":material/fact_check:", expanded=False):
                st.markdown(r.get("answer", ""))
                st.caption(
                    f"Faithfulness: {_fmt_pct(r.get('faithfulness'))} · "
                    f"Precision: {_fmt_pct(r.get('context_precision'))} · "
                    f"Recall: {_fmt_pct(r.get('context_recall'))} · "
                    f"Relevance: {_fmt_pct(r.get('answer_relevance'))}"
                )

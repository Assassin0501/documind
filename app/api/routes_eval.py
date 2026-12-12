"""
DocuMind — Evaluation API Routes
===================================
Endpoints for running RAGAS evaluation on the RAG pipeline.
Stub for Phase 1 — full implementation in Phase 5.
"""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, status

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/eval", tags=["evaluation"])


# ---------------------------------------------------------------------------
# POST /api/eval/run
# ---------------------------------------------------------------------------
@router.post(
    "/run",
    summary="Run RAGAS evaluation",
)
async def run_evaluation():
    """
    Run the RAGAS evaluation pipeline on test queries.

    **Phase 1 stub** — full implementation in Phase 5.
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Evaluation pipeline is coming in Phase 5.",
    )


# ---------------------------------------------------------------------------
# GET /api/eval/results
# ---------------------------------------------------------------------------
@router.get(
    "/results",
    summary="Get evaluation results",
)
async def get_eval_results():
    """
    Retrieve the latest evaluation results.

    **Phase 1 stub** — full implementation in Phase 5.
    """
    raise HTTPException(
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
        detail="Evaluation results are coming in Phase 5.",
    )

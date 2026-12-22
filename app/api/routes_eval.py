"""
DocuMind — Evaluation API Routes (Phase 5)
============================================
Endpoints for running RAG evaluation and retrieving saved metric summaries.
"""

from __future__ import annotations

import logging
from typing import Optional

from fastapi import APIRouter, HTTPException, status

from app.models.schemas import EvalRunRequest, EvalSummary
from evaluation.eval_runner import (
    list_eval_history,
    load_latest_summary,
    run_evaluation as execute_evaluation,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/eval", tags=["evaluation"])


@router.post(
    "/run",
    response_model=EvalSummary,
    summary="Run RAG evaluation suite",
)
async def run_evaluation(request: Optional[EvalRunRequest] = None):
    """Run evaluation on provided queries or `evaluation/test_queries.json`."""
    req = request or EvalRunRequest()
    try:
        return await execute_evaluation(
            queries=req.queries,
            use_hyde=req.use_hyde,
            use_reranker=req.use_reranker,
            top_k=req.top_k,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc))
    except Exception as exc:
        logger.error("Evaluation run failed: %s", exc)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation failed: {exc}",
        )


@router.get(
    "/results",
    summary="Get latest evaluation results and run history",
)
async def get_eval_results():
    """Return latest saved evaluation summary plus historical run trend list."""
    latest = load_latest_summary()
    history = list_eval_history(limit=20)
    return {
        "latest": latest.model_dump() if latest else None,
        "history": history,
    }

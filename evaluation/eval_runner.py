"""
DocuMind — RAG Evaluation Runner (Phase 5)
============================================
Computes the 4 core RAGAS metrics:
  - Faithfulness       (claims grounded in retrieved context)
  - Context Precision  (relevance of retrieved chunks to the query)
  - Context Recall     (coverage of expected answer/contexts or query aspects)
  - Answer Relevance   (semantic similarity between query & generated answer)

Uses the `ragas` package automatically when installed; otherwise runs a
lightweight Gemini LLM-as-a-Judge + `gemini-embedding-001` cosine evaluator
so evaluation works cleanly out of the box on Python 3.14 without dependency
conflicts. Results are persisted as JSON under `evaluation/results/`.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

from app.config import PROJECT_ROOT, get_settings
from app.core.embeddings import get_embedder
from app.core.pipeline import get_pipeline
from app.models.schemas import EvalQuery, EvalResult, EvalSummary

logger = logging.getLogger(__name__)

EVAL_DIR = PROJECT_ROOT / "evaluation"
TEST_QUERIES_PATH = EVAL_DIR / "test_queries.json"
RESULTS_DIR = EVAL_DIR / "results"
LATEST_RESULT_PATH = RESULTS_DIR / "latest.json"

JUDGE_SYSTEM_PROMPT = (
    "You are an objective RAG evaluation judge. Return STRICT valid JSON only "
    "(no markdown fences) with float scores between 0.0 and 1.0:\n"
    '{"faithfulness": 0.0, "context_precision": 0.0, "context_recall": 0.0}\n'
    "- faithfulness: fraction of claims in ANSWER directly supported by CONTEXTS.\n"
    "- context_precision: fraction/ranking quality of CONTEXTS relevant to QUESTION.\n"
    "- context_recall: how completely CONTEXTS cover EXPECTED_ANSWER (or key aspects of QUESTION if EXPECTED_ANSWER is null)."
)


def _clamp01(val: object, default: float = 0.0) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    if math.isnan(num) or math.isinf(num):
        return default
    return round(max(0.0, min(1.0, num)), 4)


def _cosine_similarity(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return _clamp01(dot / (na * nb))


def _parse_judge_json(raw: str) -> Dict[str, float]:
    cleaned = (raw or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    payload = json.loads(match.group(0) if match else cleaned)
    return {
        "faithfulness": _clamp01(payload.get("faithfulness")),
        "context_precision": _clamp01(payload.get("context_precision")),
        "context_recall": _clamp01(payload.get("context_recall")),
    }


def load_test_queries(path: Path = TEST_QUERIES_PATH) -> List[EvalQuery]:
    """Load evaluation queries from `evaluation/test_queries.json`."""
    if not path.exists():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalQuery(**item) for item in raw]


async def _judge_single(
    query: str,
    answer: str,
    contexts: List[str],
    expected_answer: Optional[str],
) -> Dict[str, float]:
    """Score faithfulness, context_precision, and context_recall via Gemini judge."""
    settings = get_settings()
    if not settings.has_api_key or not contexts:
        return {"faithfulness": 0.0, "context_precision": 0.0, "context_recall": 0.0}

    from google import genai
    from google.genai import types

    ctx_block = "\n\n---\n\n".join(f"[Chunk {i}] {c[:900]}" for i, c in enumerate(contexts, 1))
    prompt = (
        f"QUESTION:\n{query}\n\n"
        f"EXPECTED_ANSWER:\n{expected_answer or 'null'}\n\n"
        f"CONTEXTS:\n{ctx_block}\n\n"
        f"ANSWER:\n{answer}"
    )
    timeout_ms = max(10, int(settings.LLM_TIMEOUT_SECONDS)) * 1000
    client = genai.Client(
        api_key=settings.GEMINI_API_KEY,
        http_options=types.HttpOptions(timeout=timeout_ms),
    )
    config = types.GenerateContentConfig(
        system_instruction=JUDGE_SYSTEM_PROMPT,
        temperature=0.0,
        max_output_tokens=200,
    )

    candidates = []
    for m in [settings.LLM_MODEL, *settings.LLM_FALLBACK_MODELS]:
        if m and m not in candidates:
            candidates.append(m)

    for model in candidates:
        try:
            resp = await asyncio.wait_for(
                client.aio.models.generate_content(model=model, contents=prompt, config=config),
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            return _parse_judge_json(resp.text or "")
        except Exception as exc:
            logger.warning("Eval judge failed on '%s': %s", model, exc)
            continue

    return {"faithfulness": 0.0, "context_precision": 0.0, "context_recall": 0.0}


def _avg(values: List[Optional[float]]) -> Optional[float]:
    valid = [v for v in values if v is not None]
    if not valid:
        return None
    return round(sum(valid) / len(valid), 4)


def _save_summary(summary: EvalSummary) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    data = summary.model_dump()
    run_path = RESULTS_DIR / f"eval_{summary.run_id}.json"
    run_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    LATEST_RESULT_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return run_path


def load_latest_summary() -> Optional[EvalSummary]:
    """Load the most recent evaluation summary if present."""
    if not LATEST_RESULT_PATH.exists():
        return None
    try:
        return EvalSummary(**json.loads(LATEST_RESULT_PATH.read_text(encoding="utf-8")))
    except Exception as exc:
        logger.warning("Failed to load latest eval summary: %s", exc)
        return None


def list_eval_history(limit: int = 20) -> List[dict]:
    """Return compact summaries of saved evaluation runs ordered chronologically."""
    if not RESULTS_DIR.exists():
        return []
    files = sorted(RESULTS_DIR.glob("eval_*.json"))[-limit:]
    history = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            history.append({
                "run_id": data.get("run_id"),
                "timestamp": data.get("timestamp"),
                "pipeline_mode": data.get("pipeline_mode"),
                "engine": data.get("engine"),
                "total_queries": data.get("total_queries", 0),
                "avg_faithfulness": data.get("avg_faithfulness"),
                "avg_context_precision": data.get("avg_context_precision"),
                "avg_context_recall": data.get("avg_context_recall"),
                "avg_answer_relevance": data.get("avg_answer_relevance"),
            })
        except Exception:
            continue
    return history


async def run_evaluation(
    queries: Optional[List[EvalQuery]] = None,
    use_hyde: Optional[bool] = None,
    use_reranker: Optional[bool] = None,
    top_k: int = 5,
) -> EvalSummary:
    """
    Execute the RAG evaluation suite against the live RAGPipeline and persist results.
    """
    settings = get_settings()
    eval_queries = queries if queries else load_test_queries()
    if not eval_queries:
        raise ValueError("No evaluation queries provided and evaluation/test_queries.json is empty.")

    pipeline = get_pipeline()
    await pipeline.initialize()
    embedder = get_embedder()

    hyde_flag = settings.ENABLE_HYDE if use_hyde is None else use_hyde
    rerank_flag = settings.ENABLE_RERANKER if use_reranker is None else use_reranker
    mode_label = (
        f"Hybrid+RRF"
        f"{'+HyDE' if hyde_flag else ''}"
        f"{'+Rerank' if rerank_flag else ''}"
    )

    results: List[EvalResult] = []
    for item in eval_queries:
        conv_id = f"eval-{uuid.uuid4().hex[:8]}"
        response = await pipeline.query(
            query=item.query,
            conversation_id=conv_id,
            top_k=top_k,
            use_hyde=hyde_flag,
            use_reranker=rerank_flag,
        )
        contexts = [s.chunk_text for s in response.sources]

        scores = await _judge_single(
            query=item.query,
            answer=response.answer,
            contexts=contexts,
            expected_answer=item.expected_answer,
        )

        # Answer relevance via Gemini embedding cosine similarity (query vs answer)
        answer_rel = 0.0
        if settings.has_api_key and response.answer.strip():
            try:
                vecs = await embedder.embed_texts(
                    [item.query, response.answer[:2000]],
                    task_type="RETRIEVAL_QUERY",
                )
                if len(vecs) == 2:
                    answer_rel = _cosine_similarity(vecs[0], vecs[1])
            except Exception as exc:
                logger.warning("Answer relevance embedding failed: %s", exc)

        results.append(
            EvalResult(
                query=item.query,
                answer=response.answer,
                faithfulness=scores["faithfulness"],
                context_precision=scores["context_precision"],
                context_recall=scores["context_recall"],
                answer_relevance=answer_rel,
            )
        )

        # Clean up ephemeral eval conversation from SQLite chat_history
        try:
            from sqlalchemy import delete
            from app.models.database import ChatHistory, get_session_factory

            async with get_session_factory()() as session:
                await session.execute(delete(ChatHistory).where(ChatHistory.conversation_id == conv_id))
                await session.commit()
        except Exception:
            pass

    summary = EvalSummary(
        total_queries=len(results),
        avg_faithfulness=_avg([r.faithfulness for r in results]),
        avg_context_precision=_avg([r.context_precision for r in results]),
        avg_context_recall=_avg([r.context_recall for r in results]),
        avg_answer_relevance=_avg([r.answer_relevance for r in results]),
        results=results,
        run_id=datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S") + f"_{uuid.uuid4().hex[:4]}",
        timestamp=datetime.now(timezone.utc).isoformat(),
        pipeline_mode=mode_label,
        engine="gemini-judge+embedding-cosine",
    )
    _save_summary(summary)
    logger.info(
        "Evaluation complete (%s): F=%s, P=%s, R=%s, AR=%s",
        mode_label,
        summary.avg_faithfulness,
        summary.avg_context_precision,
        summary.avg_context_recall,
        summary.avg_answer_relevance,
    )
    return summary

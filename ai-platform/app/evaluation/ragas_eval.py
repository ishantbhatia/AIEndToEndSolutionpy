"""RAGAS evaluation — measure RAG pipeline quality.

Metrics computed (RAGAS 0.2+ API):
  - Faithfulness: Is the answer grounded in the retrieved context?
  - ResponseRelevancy: Does the answer address the question?
  - ContextPrecision: Are the retrieved chunks relevant?
  - ContextRecall: Did we retrieve all necessary information? (requires ground_truth)
"""

from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import EvaluationResult

logger = logging.getLogger(__name__)


def evaluate_rag_response(
    db: Session,
    question: str,
    answer: str,
    contexts: list[str],
    ground_truth: str | None = None,
    conversation_id: str | None = None,
) -> dict[str, Any]:
    """Run RAGAS evaluation on a single RAG response.

    Uses the RAGAS 0.2+ class-based metrics API.

    Args:
        db: Database session for storing results.
        question: The user's question.
        answer: The generated answer.
        contexts: List of context strings used to generate the answer.
        ground_truth: Optional ground truth answer for recall metrics.
        conversation_id: Optional conversation ID to link the evaluation.

    Returns:
        Dictionary with metric scores.
    """
    if not settings.ragas_enabled:
        return {"status": "disabled", "message": "RAGAS evaluation is disabled"}

    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            ContextPrecision,
            Faithfulness,
            ResponseRelevancy,
        )

        # Build the evaluation dataset
        eval_data: dict[str, list] = {
            "user_input": [question],
            "response": [answer],
            "retrieved_contexts": [contexts],
        }
        metrics = [Faithfulness(), ResponseRelevancy(), ContextPrecision()]

        if ground_truth:
            from ragas.metrics import ContextRecall

            eval_data["reference"] = [ground_truth]
            metrics.append(ContextRecall())

        dataset = Dataset.from_dict(eval_data)

        # Run evaluation
        result = evaluate(dataset=dataset, metrics=metrics)
        scores = result.to_pandas().iloc[0].to_dict()

        # Store in PostgreSQL
        eval_record = EvaluationResult(
            conversation_id=conversation_id,
            question=question,
            answer=answer,
            contexts=json.dumps(contexts),
            ground_truth=ground_truth,
            faithfulness=scores.get("faithfulness"),
            answer_relevancy=scores.get("answer_relevancy"),
            context_precision=scores.get("context_precision"),
            context_recall=scores.get("context_recall"),
        )
        db.add(eval_record)
        db.commit()

        logger.info("RAGAS evaluation complete: %s", scores)
        return {
            "status": "success",
            "scores": {
                "faithfulness": scores.get("faithfulness"),
                "answer_relevancy": scores.get("answer_relevancy"),
                "context_precision": scores.get("context_precision"),
                "context_recall": scores.get("context_recall"),
            },
        }

    except ImportError as e:
        logger.warning("RAGAS or datasets not installed — skipping evaluation: %s", e)
        return {"status": "error", "message": f"Missing package: {e}"}
    except Exception as e:
        logger.error("RAGAS evaluation failed: %s", e, exc_info=True)
        return {"status": "error", "message": str(e)}


def get_evaluation_history(db: Session, limit: int = 50) -> list[dict[str, Any]]:
    """Retrieve recent evaluation results from PostgreSQL."""
    results = (
        db.query(EvaluationResult)
        .order_by(EvaluationResult.created_at.desc())
        .limit(limit)
        .all()
    )
    return [
        {
            "id": str(r.id),
            "question": r.question,
            "faithfulness": r.faithfulness,
            "answer_relevancy": r.answer_relevancy,
            "context_precision": r.context_precision,
            "context_recall": r.context_recall,
            "created_at": r.created_at.isoformat() if r.created_at else None,
        }
        for r in results
    ]

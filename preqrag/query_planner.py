# preqrag/query_planner.py

from __future__ import annotations

from typing import Any, Dict

from preqrag.classifier import QuestionClassifier
from preqrag.intent_detector import IntentDetector
from preqrag.rewriter import QuestionRewriter


class QueryPlanner:
    """
    PreQRAG Query Planner (SIGIR '25 Paper Architecture).
    Coordinates:
    1. Question Classification (ML model + Paper Rule-Based structural safety check)
    2. Question Rewriting (Single-doc sparse/dense dual rewrite OR Multi-doc sub-question decomposition)
    """

    @staticmethod
    def plan(query: str) -> Dict[str, Any]:
        query_str = (query or "").strip()

        # Step 1: Question Classification
        classification = QuestionClassifier.classify(query_str)
        is_multi_doc = classification["is_multi_doc"]
        intent = IntentDetector.detect(query_str, classification=classification)

        # Step 2: Question Rewriting
        rewrite_data = QuestionRewriter.rewrite(query_str, is_multi_doc=is_multi_doc)

        return {
            "original_query": query_str,
            "question_type": classification["question_type"],
            "is_multi_doc": is_multi_doc,
            "classification": classification,
            "intent": intent,
            "strategy": rewrite_data["strategy"],
            "sparse_rewrite": rewrite_data.get("sparse_rewrite", query_str),
            "dense_rewrite": rewrite_data.get("dense_rewrite", query_str),
            "sub_questions": rewrite_data.get("sub_questions", []),
            "sub_plans": rewrite_data.get("sub_plans", []),
            "expanded_queries": rewrite_data.get("expanded_queries", [query_str]),
        }
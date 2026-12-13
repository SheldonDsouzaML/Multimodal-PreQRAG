# preqrag/classifier.py

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "production_complexity_classifier"
    / "query_complexity_classifier.pkl"
)


# ============================================================
# STRUCTURAL LINGUISTIC FEATURES (24 Features matching training)
# ============================================================

CONNECTOR_WORDS = [
    "and",
    "or",
    "that",
    "which",
    "whose",
    "where",
    "when",
    "while",
    "after",
    "before",
    "because",
    "with",
    "from",
    "by",
    "of",
]

RELATIONAL_PATTERNS = [
    r"\bof the\b",
    r"\bof a\b",
    r"\bwho\b.*\bwho\b",
    r"\bwhere\b.*\bwhere\b",
    r"\bthat\b.*\bthat\b",
    r"\bwhich\b.*\bwhich\b",
    r"\bthe person\b",
    r"\bthe person who\b",
    r"\bthe country\b",
    r"\bthe city\b",
    r"\bthe actor\b",
    r"\bthe singer\b",
    r"\bthe company\b",
    r"\bthe university\b",
    r"\bthe organization\b",
    r"\bthe group\b",
    r"\bthe team\b",
    r"\bthe place\b",
]

# Explicit multi-document rules (Paper Section 2.1 & Table 1)
COMPARISON_PATTERNS = [
    r"\bcompare\b",
    r"\bcomparison\b",
    r"\bdifference between\b",
    r"\bversus\b",
    r"\bvs\.?\b",
    r"\bhow do (?:both|the two)\b",
    r"\bdiffer from\b",
    r"\bsimilarities and differences\b",
]

COMPOUND_QUESTION_PATTERNS = [
    r"\band (?:what|how|why|who|when|where|which|is|are|can|does|did|will)\b",
    r"\bas well as (?:what|how|why|who|when|where|which)\b",
    r"\balong with (?:what|how|why|who|when|where|which)\b",
    r"\bin addition to\b",
]


def count_occurrences(text: str, word: str) -> int:
    return len(re.findall(rf"\b{re.escape(word)}\b", text.lower()))


def extract_structural_features(questions: list[str]) -> csr_matrix:
    rows = []
    for question in questions:
        text = str(question)
        lower = text.lower()
        words = re.findall(r"\b\w+\b", lower)
        word_count = len(words)
        character_count = len(text)

        if word_count > 0:
            average_word_length = sum(len(word) for word in words) / word_count
            unique_word_ratio = len(set(words)) / word_count
        else:
            average_word_length = 0.0
            unique_word_ratio = 0.0

        question_marks = text.count("?")
        commas = text.count(",")
        semicolons = text.count(";")
        colons = text.count(":")
        conjunction_count = len(re.findall(r"\b(and|but|yet)\b", lower))
        or_count = count_occurrences(text, "or")
        who_count = count_occurrences(text, "who")
        what_count = count_occurrences(text, "what")
        where_count = count_occurrences(text, "where")
        which_count = count_occurrences(text, "which")
        when_count = count_occurrences(text, "when")
        why_count = count_occurrences(text, "why")
        how_count = count_occurrences(text, "how")

        connector_count = sum(
            count_occurrences(text, word) for word in CONNECTOR_WORDS
        )
        relational_count = sum(
            1 for pattern in RELATIONAL_PATTERNS if re.search(pattern, lower)
        )
        question_ratio = (
            question_marks / word_count if word_count else 0.0
        )
        connector_ratio = (
            connector_count / word_count if word_count else 0.0
        )
        digit_count = len(re.findall(r"\d", text))
        uppercase_token_count = len(re.findall(r"\b[A-Z][A-Z]+\b", text))
        parenthesis_count = text.count("(") + text.count(")")
        sentence_count = len(
            [part for part in re.split(r"[.!?]+", text) if part.strip()]
        )

        row = [
            character_count,
            word_count,
            average_word_length,
            question_marks,
            commas,
            semicolons,
            colons,
            conjunction_count,
            or_count,
            who_count,
            what_count,
            where_count,
            which_count,
            when_count,
            why_count,
            how_count,
            relational_count,
            unique_word_ratio,
            question_ratio,
            connector_ratio,
            digit_count,
            uppercase_token_count,
            parenthesis_count,
            sentence_count,
        ]
        rows.append(row)

    return csr_matrix(np.asarray(rows, dtype=np.float64))


class QuestionClassifier:
    """
    PreQRAG Question Classifier.
    Integrates:
    1. Trained Classical Machine Learning Model (LinearSVC on TF-IDF + 24 structural features)
    2. Paper Rule-Based Linguistic Classifier (achieving >=95% multi-document recall)
    """

    _ml_artifact = None

    @classmethod
    def _load_ml_model(cls):
        if cls._ml_artifact is None and MODEL_PATH.exists():
            try:
                cls._ml_artifact = joblib.load(MODEL_PATH)
            except Exception as e:
                print(f"[PreQRAG] Warning loading ML classifier: {e}")
                cls._ml_artifact = None
        return cls._ml_artifact

    @classmethod
    def classify(cls, query: str) -> Dict[str, Any]:
        query_str = (query or "").strip()
        lower = query_str.lower()

        # 1. Rule-Based Analysis (SIGIR '25 Paper Section 2.1)
        rule_signals = []

        for p in COMPARISON_PATTERNS:
            if re.search(p, lower):
                rule_signals.append(f"comparison: '{p}'")

        for p in COMPOUND_QUESTION_PATTERNS:
            if re.search(p, lower):
                rule_signals.append(f"compound query: '{p}'")

        if query_str.count("?") > 1:
            rule_signals.append("multiple question marks")

        # Multi-aspect conjunctions with multiple clauses
        clauses = [c.strip() for c in re.split(r"[,;]|\band\b", lower) if len(c.strip().split()) >= 3]
        if len(clauses) >= 2 and ("how" in lower or "what" in lower or "why" in lower):
            rule_signals.append("multi-clause query aspects")

        rule_verdict = "multi-document" if len(rule_signals) > 0 else "single-document"

        # 2. Machine Learning Model Prediction
        ml_prediction = None
        ml_confidence = 0.5
        artifact = cls._load_ml_model()

        if artifact is not None:
            try:
                model = artifact["model"]
                word_vec = artifact["word_vectorizer"]
                char_vec = artifact["char_vectorizer"]

                x_word = word_vec.transform([query_str])
                x_char = char_vec.transform([query_str])
                x_struct = extract_structural_features([query_str])
                x_combined = hstack([x_word, x_char, x_struct])

                pred_raw = model.predict(x_combined)[0]
                ml_prediction = (
                    "single-document" if pred_raw == "simple" else "multi-document"
                )

                if hasattr(model, "decision_function"):
                    df = float(model.decision_function(x_combined)[0])
                    # classes_ is ['multi-hop', 'simple']: df > 0 means 'simple', df < 0 means 'multi-hop'
                    prob_simple = 1.0 / (1.0 + np.exp(-df))
                    prob_multihop = 1.0 - prob_simple
                    conf = prob_simple if pred_raw == "simple" else prob_multihop
                    ml_confidence = round(float(conf), 4)
                else:
                    ml_confidence = 0.95
            except Exception as e:
                print(f"[PreQRAG] ML prediction error: {e}")
                ml_prediction = None

        # 3. Decision Fusion (Ensemble)
        if rule_verdict == "multi-document" or ml_prediction == "multi-document":
            final_type = "multi-document"
        else:
            final_type = "single-document"

        return {
            "query": query_str,
            "question_type": final_type,
            "is_multi_doc": final_type == "multi-document",
            "ml_prediction": ml_prediction,
            "ml_confidence": ml_confidence,
            "rule_verdict": rule_verdict,
            "rule_signals": rule_signals,
            "reasoning": (
                f"Classified as {final_type} via "
                f"{'Rule-Based detection (' + ', '.join(rule_signals) + ')' if rule_signals else 'ML Classifier (' + str(ml_prediction) + f', conf={ml_confidence:.2f})'}"
            ),
        }

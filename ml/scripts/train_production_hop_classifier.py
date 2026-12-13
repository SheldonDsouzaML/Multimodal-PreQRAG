"""
PreQRAG — Production Classical ML Hop Classifier

Purpose
-------
Estimate the reasoning depth of an already-routed MULTI-HOP query.

Classes:
    2-hop
    3-hop
    4-hop

Design principles:
    - Classical ML only
    - TF-IDF word features
    - TF-IDF character features
    - Hand-crafted structural linguistic features
    - No neural networks
    - No transformers
    - No embeddings
    - No SMOTE
    - No synthetic examples
    - No test-set training
    - Explicit leakage checks
    - Model selected only on validation Macro F1
    - Final test set remains untouched until final evaluation

The saved production artifact contains everything required for inference:
    model
    word vectorizer
    character vectorizer
    structural scaler
    labels
    feature configuration
"""

from __future__ import annotations

import json
import math
import random
import re
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC


# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "production_query_dataset"
    / "hop"
)

MODEL_DIR = (
    PROJECT_ROOT
    / "ml"
    / "models"
    / "production_hop_classifier"
)

EVAL_DIR = MODEL_DIR / "evaluation"

TRAIN_FILE = DATA_DIR / "train.jsonl"
VALIDATION_FILE = DATA_DIR / "validation.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

PRODUCTION_MODEL_FILE = MODEL_DIR / "query_hop_classifier.pkl"
METRICS_FILE = EVAL_DIR / "metrics.json"
CONFUSION_MATRIX_FILE = EVAL_DIR / "confusion_matrix_test.png"
ERROR_FILE = EVAL_DIR / "misclassified_examples.jsonl"

LABEL_ORDER = ["2-hop", "3-hop", "4-hop"]

# Word TF-IDF
WORD_NGRAM_RANGE = (1, 2)
WORD_MIN_DF = 2
WORD_MAX_DF = 0.98
WORD_SUBLINEAR_TF = True
WORD_MAX_FEATURES = 50000

# Character TF-IDF
CHAR_NGRAM_RANGE = (3, 5)
CHAR_MIN_DF = 2
CHAR_MAX_DF = 0.995
CHAR_SUBLINEAR_TF = True
CHAR_MAX_FEATURES = 100000

# Structural feature names are deliberately explicit so that the
# inference pipeline can reproduce them exactly.
STRUCTURAL_FEATURE_NAMES = [
    "char_count",
    "word_count",
    "avg_word_length",
    "unique_word_ratio",
    "question_mark_count",
    "comma_count",
    "semicolon_count",
    "colon_count",
    "parenthesis_count",
    "hyphen_count",
    "digit_count",
    "uppercase_count",
    "where_count",
    "who_count",
    "what_count",
    "which_count",
    "when_count",
    "that_count",
    "and_count",
    "or_count",
    "where_clause_count",
    "subordinating_clause_count",
    "preposition_count",
    "relational_phrase_count",
]

# A few common relational patterns in MuSiQue-style questions.
RELATIONAL_PATTERNS = [
    r"\bwhere\b",
    r"\bwho\b",
    r"\bwhat\b",
    r"\bwhich\b",
    r"\bwhen\b",
    r"\bthat\b",
    r"\bof\b",
    r"\bin\b",
    r"\bfrom\b",
    r"\bby\b",
    r"\bwith\b",
    r"\bfor\b",
    r"\bwhose\b",
    r"\bassociated with\b",
    r"\bknown for\b",
    r"\bpart of\b",
    r"\blocated in\b",
    r"\bmember of\b",
    r"\bfounded by\b",
    r"\bwritten by\b",
    r"\bplayed by\b",
]


# ============================================================================
# GENERAL UTILITIES
# ============================================================================

def print_header(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


def set_global_seed(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)


def ensure_paths() -> None:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    EVAL_DIR.mkdir(parents=True, exist_ok=True)


def require_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Required file does not exist:\n{path}")


def normalize_question(text: str) -> str:
    text = str(text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_jsonl(path: Path) -> List[dict]:
    require_file(path)

    records = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from exc

            if "question" not in item:
                raise ValueError(
                    f"Missing 'question' field on line {line_number} of {path}"
                )

            if "label" not in item:
                raise ValueError(
                    f"Missing 'label' field on line {line_number} of {path}"
                )

            item["question"] = normalize_question(item["question"])
            records.append(item)

    return records


def validate_labels(records: List[dict], split_name: str) -> None:
    invalid = sorted(
        {
            str(record["label"])
            for record in records
            if record["label"] not in LABEL_ORDER
        }
    )

    if invalid:
        raise ValueError(
            f"{split_name} contains invalid hop labels: {invalid}. "
            f"Expected exactly {LABEL_ORDER}."
        )


def question_set(records: List[dict]) -> set:
    return {
        normalize_question(record["question"]).casefold()
        for record in records
    }


def parent_set(records: List[dict]) -> set:
    return {
        str(record.get("parent_id"))
        for record in records
        if record.get("parent_id") is not None
    }


def print_distribution(records: List[dict], title: str) -> None:
    print()
    print(title)
    print("-" * 80)

    counts = Counter(record["label"] for record in records)
    total = len(records)

    for label in LABEL_ORDER:
        count = counts.get(label, 0)
        pct = (count / total * 100.0) if total else 0.0
        print(f"{label:<12} {count:>7,} ({pct:6.2f}%)")

    print(f"{'TOTAL':<12} {total:>7,}")


# ============================================================================
# LEAKAGE CHECKS
# ============================================================================

def check_split_leakage(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> None:
    print_header("CHECKING CROSS-SPLIT QUESTION OVERLAP")

    train_questions = question_set(train)
    validation_questions = question_set(validation)
    test_questions = question_set(test)

    tv = train_questions & validation_questions
    tt = train_questions & test_questions
    vt = validation_questions & test_questions

    print(f"train ∩ validation : {len(tv)}")
    print(f"train ∩ test       : {len(tt)}")
    print(f"validation ∩ test  : {len(vt)}")

    if tv or tt or vt:
        raise RuntimeError(
            "Question overlap detected between dataset splits. "
            "Do not train until the dataset is repaired."
        )

    print()
    print("PASS — No cross-split question overlap.")


def check_parent_leakage(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> None:
    print_header("CHECKING MUSIQUE PARENT-LEVEL LEAKAGE")

    train_parents = parent_set(train)
    validation_parents = parent_set(validation)
    test_parents = parent_set(test)

    tv = train_parents & validation_parents
    tt = train_parents & test_parents
    vt = validation_parents & test_parents

    print(f"train ∩ validation : {len(tv)}")
    print(f"train ∩ test       : {len(tt)}")
    print(f"validation ∩ test  : {len(vt)}")

    if tv or tt or vt:
        raise RuntimeError(
            "MuSiQue parent leakage detected between dataset splits."
        )

    print()
    print("PASS — No MuSiQue parent leakage.")


# ============================================================================
# STRUCTURAL FEATURES
# ============================================================================

def tokenize_words(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower(), flags=re.UNICODE)


def structural_features(question: str) -> np.ndarray:
    text = normalize_question(question)
    lower = text.lower()

    words = tokenize_words(text)
    word_count = len(words)

    char_count = len(text)

    if word_count:
        avg_word_length = float(
            sum(len(word) for word in words) / word_count
        )
        unique_word_ratio = float(len(set(words)) / word_count)
    else:
        avg_word_length = 0.0
        unique_word_ratio = 0.0

    def count_word(word: str) -> int:
        return len(re.findall(rf"\b{re.escape(word)}\b", lower))

    def count_pattern(pattern: str) -> int:
        return len(re.findall(pattern, lower))

    question_mark_count = text.count("?")
    comma_count = text.count(",")
    semicolon_count = text.count(";")
    colon_count = text.count(":")
    parenthesis_count = text.count("(") + text.count(")")
    hyphen_count = text.count("-")

    digit_count = sum(character.isdigit() for character in text)
    uppercase_count = sum(character.isupper() for character in text)

    where_count = count_word("where")
    who_count = count_word("who")
    what_count = count_word("what")
    which_count = count_word("which")
    when_count = count_word("when")
    that_count = count_word("that")
    and_count = count_word("and")
    or_count = count_word("or")

    where_clause_count = count_pattern(r"\bwhere\b.*?\b(?:is|was|are|were)\b")
    subordinating_clause_count = (
        count_word("that")
        + count_word("where")
        + count_word("which")
        + count_word("who")
        + count_word("when")
    )

    preposition_words = [
        "of",
        "in",
        "from",
        "by",
        "with",
        "for",
        "to",
        "at",
        "on",
        "into",
        "during",
        "after",
        "before",
        "under",
        "over",
        "between",
        "among",
    ]

    preposition_count = sum(count_word(word) for word in preposition_words)

    relational_phrase_count = sum(
        count_pattern(pattern)
        for pattern in RELATIONAL_PATTERNS
    )

    values = [
        char_count,
        word_count,
        avg_word_length,
        unique_word_ratio,
        question_mark_count,
        comma_count,
        semicolon_count,
        colon_count,
        parenthesis_count,
        hyphen_count,
        digit_count,
        uppercase_count,
        where_count,
        who_count,
        what_count,
        which_count,
        when_count,
        that_count,
        and_count,
        or_count,
        where_clause_count,
        subordinating_clause_count,
        preposition_count,
        relational_phrase_count,
    ]

    return np.asarray(values, dtype=np.float64)


def build_structural_matrix(questions: List[str]) -> csr_matrix:
    matrix = np.vstack(
        [structural_features(question) for question in questions]
    )

    return csr_matrix(matrix)


# ============================================================================
# FEATURE BUILDING
# ============================================================================

def build_features(
    train_questions: List[str],
    validation_questions: List[str],
    test_questions: List[str],
):
    print_header("BUILDING WORD TF-IDF")

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=WORD_NGRAM_RANGE,
        min_df=WORD_MIN_DF,
        max_df=WORD_MAX_DF,
        sublinear_tf=WORD_SUBLINEAR_TF,
        max_features=WORD_MAX_FEATURES,
        dtype=np.float32,
    )

    X_train_word = word_vectorizer.fit_transform(train_questions)
    X_validation_word = word_vectorizer.transform(validation_questions)
    X_test_word = word_vectorizer.transform(test_questions)

    print(f"Train shape:       {X_train_word.shape}")
    print(f"Validation shape: {X_validation_word.shape}")
    print(f"Test shape:        {X_test_word.shape}")
    print(f"Word vocabulary:   {len(word_vectorizer.vocabulary_):,}")

    print_header("BUILDING CHARACTER TF-IDF")

    char_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="char",
        ngram_range=CHAR_NGRAM_RANGE,
        min_df=CHAR_MIN_DF,
        max_df=CHAR_MAX_DF,
        sublinear_tf=CHAR_SUBLINEAR_TF,
        max_features=CHAR_MAX_FEATURES,
        dtype=np.float32,
    )

    X_train_char = char_vectorizer.fit_transform(train_questions)
    X_validation_char = char_vectorizer.transform(validation_questions)
    X_test_char = char_vectorizer.transform(test_questions)

    print(f"Train shape:       {X_train_char.shape}")
    print(f"Validation shape: {X_validation_char.shape}")
    print(f"Test shape:        {X_test_char.shape}")
    print(f"Character vocabulary: {len(char_vectorizer.vocabulary_):,}")

    print_header("BUILDING STRUCTURAL FEATURES")

    X_train_struct = build_structural_matrix(train_questions)
    X_validation_struct = build_structural_matrix(validation_questions)
    X_test_struct = build_structural_matrix(test_questions)

    # Scale structural features without densifying the sparse TF-IDF matrices.
    structural_scaler = MaxAbsScaler()

    X_train_struct = structural_scaler.fit_transform(X_train_struct)
    X_validation_struct = structural_scaler.transform(X_validation_struct)
    X_test_struct = structural_scaler.transform(X_test_struct)

    print(f"Train shape:       {X_train_struct.shape}")
    print(f"Validation shape: {X_validation_struct.shape}")
    print(f"Test shape:        {X_test_struct.shape}")

    print_header("COMBINING FEATURES")

    # Character and word TF-IDF are already normalized.
    # Structural features are scaled separately and then concatenated.
    X_train = hstack(
        [X_train_word, X_train_char, X_train_struct],
        format="csr",
    )

    X_validation = hstack(
        [X_validation_word, X_validation_char, X_validation_struct],
        format="csr",
    )

    X_test = hstack(
        [X_test_word, X_test_char, X_test_struct],
        format="csr",
    )

    print(f"Combined train shape:      {X_train.shape}")
    print(f"Combined validation shape: {X_validation.shape}")
    print(f"Combined test shape:       {X_test.shape}")

    return (
        X_train,
        X_validation,
        X_test,
        word_vectorizer,
        char_vectorizer,
        structural_scaler,
    )


# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(
    model,
    X,
    y,
    title: str,
    print_report: bool = True,
) -> Dict:
    y_pred = model.predict(X)

    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(
        y,
        y_pred,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )
    recall = recall_score(
        y,
        y_pred,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )
    macro_f1 = f1_score(
        y,
        y_pred,
        labels=LABEL_ORDER,
        average="macro",
        zero_division=0,
    )
    weighted_f1 = f1_score(
        y,
        y_pred,
        labels=LABEL_ORDER,
        average="weighted",
        zero_division=0,
    )

    print_header(f"MODEL: {title}")

    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall   : {recall:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print(f"Weighted F1    : {weighted_f1:.4f}")

    if print_report:
        print()
        print("Classification Report")
        print()
        print(
            classification_report(
                y,
                y_pred,
                labels=LABEL_ORDER,
                target_names=LABEL_ORDER,
                digits=4,
                zero_division=0,
            )
        )

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "predictions": y_pred,
    }


def adjacent_hop_accuracy(y_true: List[str], y_pred: List[str]) -> float:
    """
    A useful ordinal-aware metric.

    A prediction is considered acceptable for this metric when it is:
        exact
        OR one hop away.

    Examples:
        2 -> 2 : correct
        2 -> 3 : adjacent
        3 -> 2 : adjacent
        3 -> 4 : adjacent
        2 -> 4 : not adjacent
    """
    label_to_number = {
        "2-hop": 2,
        "3-hop": 3,
        "4-hop": 4,
    }

    correct_or_adjacent = 0

    for actual, predicted in zip(y_true, y_pred):
        if abs(
            label_to_number[actual]
            - label_to_number[predicted]
        ) <= 1:
            correct_or_adjacent += 1

    return correct_or_adjacent / len(y_true) if y_true else 0.0


def exact_hop_accuracy(y_true: List[str], y_pred: List[str]) -> float:
    return accuracy_score(y_true, y_pred)


def calculate_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
) -> np.ndarray:
    return confusion_matrix(
        y_true,
        y_pred,
        labels=LABEL_ORDER,
    )


# ============================================================================
# CONFIDENCE / MARGIN ANALYSIS
# ============================================================================

def decision_scores(model, X) -> np.ndarray:
    """
    Return decision scores for LinearSVC.

    For three classes, sklearn returns:
        shape = (n_samples, 3)

    These are margins, not calibrated probabilities.
    """
    if not hasattr(model, "decision_function"):
        raise TypeError(
            f"{type(model).__name__} does not expose decision_function()."
        )

    scores = model.decision_function(X)

    if scores.ndim == 1:
        scores = scores.reshape(-1, 1)

    return np.asarray(scores)


def margin_statistics(scores: np.ndarray) -> Dict:
    """
    Margin confidence is deliberately NOT presented as a probability.

    We calculate:
        top_score
        second_score
        margin = top - second

    Larger margin generally indicates a more decisive classifier output.
    """
    if scores.shape[1] < 2:
        return {
            "mean_margin": None,
            "median_margin": None,
            "p10_margin": None,
            "p90_margin": None,
        }

    sorted_scores = np.sort(scores, axis=1)

    top = sorted_scores[:, -1]
    second = sorted_scores[:, -2]

    margins = top - second

    return {
        "mean_margin": float(np.mean(margins)),
        "median_margin": float(np.median(margins)),
        "p10_margin": float(np.percentile(margins, 10)),
        "p90_margin": float(np.percentile(margins, 90)),
    }


# ============================================================================
# ERROR ANALYSIS
# ============================================================================

def save_misclassified_examples(
    records: List[dict],
    y_pred: np.ndarray,
) -> None:
    with ERROR_FILE.open("w", encoding="utf-8") as f:
        for record, prediction in zip(records, y_pred):
            actual = record["label"]

            if actual == prediction:
                continue

            output = {
                "id": record.get("id"),
                "parent_id": record.get("parent_id"),
                "question": record["question"],
                "actual": actual,
                "predicted": str(prediction),
                "hop_distance": abs(
                    int(actual[0]) - int(str(prediction)[0])
                ),
                "source": record.get("source"),
            }

            f.write(json.dumps(output, ensure_ascii=False) + "\n")

    print()
    print(f"Misclassified examples saved to:")
    print(ERROR_FILE)


# ============================================================================
# PLOTTING
# ============================================================================

def save_confusion_matrix(
    y_true: List[str],
    y_pred: List[str],
) -> None:
    matrix = calculate_confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(7, 6))

    image = ax.imshow(matrix)

    ax.set_xticks(range(len(LABEL_ORDER)))
    ax.set_yticks(range(len(LABEL_ORDER)))
    ax.set_xticklabels(LABEL_ORDER)
    ax.set_yticklabels(LABEL_ORDER)

    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Production Hop Classifier — Test Confusion Matrix")

    threshold = matrix.max() / 2.0 if matrix.size else 0.0

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    fig.savefig(CONFUSION_MATRIX_FILE, dpi=180)
    plt.close(fig)

    print()
    print("Confusion matrix saved to:")
    print(CONFUSION_MATRIX_FILE)


# ============================================================================
# PRODUCTION INFERENCE HELPER
# ============================================================================

def build_production_artifact(
    model,
    word_vectorizer,
    char_vectorizer,
    structural_scaler,
) -> Dict:
    return {
        "model": model,
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "structural_scaler": structural_scaler,
        "labels": LABEL_ORDER,
        "model_name": type(model).__name__,
        "random_state": RANDOM_STATE,
        "word_ngram_range": WORD_NGRAM_RANGE,
        "char_ngram_range": CHAR_NGRAM_RANGE,
        "word_min_df": WORD_MIN_DF,
        "word_max_df": WORD_MAX_DF,
        "word_max_features": WORD_MAX_FEATURES,
        "char_min_df": CHAR_MIN_DF,
        "char_max_df": CHAR_MAX_DF,
        "char_max_features": CHAR_MAX_FEATURES,
        "structural_feature_names": STRUCTURAL_FEATURE_NAMES,
        "feature_version": "production-hop-v1",
    }


def predict_with_artifact(
    artifact: Dict,
    questions: List[str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Production inference function.

    Returns:
        predictions
        decision scores
    """
    word_vectorizer = artifact["word_vectorizer"]
    char_vectorizer = artifact["char_vectorizer"]
    structural_scaler = artifact["structural_scaler"]
    model = artifact["model"]

    normalized = [normalize_question(q) for q in questions]

    X_word = word_vectorizer.transform(normalized)
    X_char = char_vectorizer.transform(normalized)

    X_struct = build_structural_matrix(normalized)
    X_struct = structural_scaler.transform(X_struct)

    X = hstack(
        [X_word, X_char, X_struct],
        format="csr",
    )

    predictions = model.predict(X)
    scores = decision_scores(model, X)

    return predictions, scores


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    set_global_seed()
    ensure_paths()

    print_header("PreQRAG — Production Classical ML Hop Classifier")

    print(
        """
Purpose:
Estimate hop depth AFTER the complexity router has identified
a query as multi-hop.

Classes:
2-hop
3-hop
4-hop

Approach:
TF-IDF + structural linguistic features
+ classical classifiers

No neural networks.
No transformers.
No embeddings.
No SMOTE.
No synthetic examples.
No test-set training.
No dataset modification during training.
No probability claims from raw SVM margins.
Random seed = 42
""".strip()
    )

    # ----------------------------------------------------------------------
    # Check files
    # ----------------------------------------------------------------------

    print_header("CHECKING DATASET FILES")

    for path in [TRAIN_FILE, VALIDATION_FILE, TEST_FILE]:
        require_file(path)
        print(path)

    # ----------------------------------------------------------------------
    # Load
    # ----------------------------------------------------------------------

    print_header("LOADING DATASETS")

    train_records = load_jsonl(TRAIN_FILE)
    validation_records = load_jsonl(VALIDATION_FILE)
    test_records = load_jsonl(TEST_FILE)

    validate_labels(train_records, "TRAIN")
    validate_labels(validation_records, "VALIDATION")
    validate_labels(test_records, "TEST")

    print(f"Training examples   : {len(train_records):,}")
    print(f"Validation examples : {len(validation_records):,}")
    print(f"Test examples       : {len(test_records):,}")

    print_distribution(train_records, "TRAIN DISTRIBUTION")
    print_distribution(validation_records, "VALIDATION DISTRIBUTION")
    print_distribution(test_records, "TEST DISTRIBUTION")

    # ----------------------------------------------------------------------
    # Leakage
    # ----------------------------------------------------------------------

    check_split_leakage(
        train_records,
        validation_records,
        test_records,
    )

    check_parent_leakage(
        train_records,
        validation_records,
        test_records,
    )

    # ----------------------------------------------------------------------
    # Prepare text / labels
    # ----------------------------------------------------------------------

    train_questions = [r["question"] for r in train_records]
    validation_questions = [r["question"] for r in validation_records]
    test_questions = [r["question"] for r in test_records]

    y_train = np.asarray(
        [r["label"] for r in train_records],
        dtype=object,
    )

    y_validation = np.asarray(
        [r["label"] for r in validation_records],
        dtype=object,
    )

    y_test = np.asarray(
        [r["label"] for r in test_records],
        dtype=object,
    )

    # ----------------------------------------------------------------------
    # Features
    # ----------------------------------------------------------------------

    (
        X_train,
        X_validation,
        X_test,
        word_vectorizer,
        char_vectorizer,
        structural_scaler,
    ) = build_features(
        train_questions,
        validation_questions,
        test_questions,
    )

    # ----------------------------------------------------------------------
    # Models
    # ----------------------------------------------------------------------

    print_header("VALIDATION MODEL COMPARISON")

    models = {
        "logistic_regression": LogisticRegression(
            solver="liblinear",
            multi_class="ovr",
            class_weight=None,
            C=2.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "logistic_regression_balanced": LogisticRegression(
            solver="liblinear",
            multi_class="ovr",
            class_weight="balanced",
            C=2.0,
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "linear_svm": LinearSVC(
            C=1.0,
            class_weight=None,
            max_iter=10000,
            tol=1e-4,
            random_state=RANDOM_STATE,
        ),
        "linear_svm_balanced": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            tol=1e-4,
            random_state=RANDOM_STATE,
        ),
    }

    validation_results = {}

    for model_name, model in models.items():
        print()
        print(f"TRAINING: {model_name}")

        with warnings.catch_warnings():
            warnings.simplefilter("default")
            model.fit(X_train, y_train)

        result = evaluate_model(
            model,
            X_validation,
            y_validation,
            f"{model_name} — VALIDATION",
        )

        validation_results[model_name] = {
            key: value
            for key, value in result.items()
            if key != "predictions"
        }

    # ----------------------------------------------------------------------
    # Comparison
    # ----------------------------------------------------------------------

    print_header("MODEL COMPARISON")

    print(
        f"{'Model':<38} {'Accuracy':>10} {'Macro F1':>12}"
    )
    print("-" * 65)

    for model_name, result in validation_results.items():
        print(
            f"{model_name:<38} "
            f"{result['accuracy']:>10.4f} "
            f"{result['macro_f1']:>12.4f}"
        )

    best_model_name = max(
        validation_results,
        key=lambda name: validation_results[name]["macro_f1"],
    )

    best_model = models[best_model_name]

    print_header("BEST VALIDATION MODEL")

    print(f"Model     : {best_model_name}")
    print(f"Accuracy  : {validation_results[best_model_name]['accuracy']:.4f}")
    print(f"Macro F1  : {validation_results[best_model_name]['macro_f1']:.4f}")

    # ----------------------------------------------------------------------
    # FINAL TEST
    # ----------------------------------------------------------------------

    print_header("FINAL TEST EVALUATION")

    test_result = evaluate_model(
        best_model,
        X_test,
        y_test,
        f"{best_model_name} — FINAL TEST",
    )

    test_predictions = test_result["predictions"]

    exact_accuracy = exact_hop_accuracy(
        y_test.tolist(),
        test_predictions.tolist(),
    )

    adjacent_accuracy = adjacent_hop_accuracy(
        y_test.tolist(),
        test_predictions.tolist(),
    )

    print("Ordinal-aware evaluation")
    print(f"Exact hop accuracy      : {exact_accuracy:.4f}")
    print(
        f"Exact-or-adjacent accuracy: "
        f"{adjacent_accuracy:.4f}"
    )

    # ----------------------------------------------------------------------
    # Confidence / margin analysis
    # ----------------------------------------------------------------------

    print_header("TEST DECISION-MARGIN ANALYSIS")

    scores = decision_scores(best_model, X_test)
    margin_info = margin_statistics(scores)

    print(
        "Raw LinearSVC decision margins are NOT probabilities."
    )

    print(
        f"Mean top-vs-second margin   : "
        f"{margin_info['mean_margin']:.6f}"
    )
    print(
        f"Median top-vs-second margin : "
        f"{margin_info['median_margin']:.6f}"
    )
    print(
        f"P10 margin                  : "
        f"{margin_info['p10_margin']:.6f}"
    )
    print(
        f"P90 margin                  : "
        f"{margin_info['p90_margin']:.6f}"
    )

    # ----------------------------------------------------------------------
    # Confusion matrix
    # ----------------------------------------------------------------------

    save_confusion_matrix(
        y_test.tolist(),
        test_predictions.tolist(),
    )

    # ----------------------------------------------------------------------
    # Error analysis
    # ----------------------------------------------------------------------

    save_misclassified_examples(
        test_records,
        test_predictions,
    )

    # ----------------------------------------------------------------------
    # Per-class confusion analysis
    # ----------------------------------------------------------------------

    print_header("PER-CLASS TEST ANALYSIS")

    matrix = calculate_confusion_matrix(
        y_test.tolist(),
        test_predictions.tolist(),
    )

    for index, label in enumerate(LABEL_ORDER):
        actual = int(matrix[index].sum())
        correct = int(matrix[index, index])

        recall_value = (
            correct / actual
            if actual
            else 0.0
        )

        print(
            f"{label:<8} "
            f"actual={actual:>5} "
            f"correct={correct:>5} "
            f"recall={recall_value:.4f}"
        )

    print()
    print("MOST COMMON MISCLASSIFICATIONS")

    errors = []

    for actual_index, actual_label in enumerate(LABEL_ORDER):
        for predicted_index, predicted_label in enumerate(LABEL_ORDER):
            if actual_index == predicted_index:
                continue

            count = int(matrix[actual_index, predicted_index])

            if count:
                errors.append(
                    (
                        count,
                        actual_label,
                        predicted_label,
                    )
                )

    errors.sort(reverse=True)

    for count, actual_label, predicted_label in errors:
        print(
            f"{actual_label:>6} -> {predicted_label:<6}: {count}"
        )

    # ----------------------------------------------------------------------
    # Save artifact
    # ----------------------------------------------------------------------

    print_header("SAVING PRODUCTION PIPELINE")

    artifact = build_production_artifact(
        best_model,
        word_vectorizer,
        char_vectorizer,
        structural_scaler,
    )

    joblib.dump(
        artifact,
        PRODUCTION_MODEL_FILE,
        compress=3,
    )

    print("Production model saved to:")
    print(PRODUCTION_MODEL_FILE)

    # ----------------------------------------------------------------------
    # Save metrics
    # ----------------------------------------------------------------------

    metrics = {
        "project": "PreQRAG",
        "component": "production_hop_classifier",
        "version": "production-hop-v1",
        "task": "multi-hop depth classification",
        "classes": LABEL_ORDER,
        "random_state": RANDOM_STATE,
        "training_examples": len(train_records),
        "validation_examples": len(validation_records),
        "test_examples": len(test_records),
        "best_model": best_model_name,
        "validation": {
            name: result
            for name, result in validation_results.items()
        },
        "test": {
            "accuracy": test_result["accuracy"],
            "macro_precision": test_result["macro_precision"],
            "macro_recall": test_result["macro_recall"],
            "macro_f1": test_result["macro_f1"],
            "weighted_f1": test_result["weighted_f1"],
            "exact_hop_accuracy": exact_accuracy,
            "exact_or_adjacent_accuracy": adjacent_accuracy,
            "decision_margin": margin_info,
        },
        "features": {
            "word_tfidf": {
                "ngram_range": list(WORD_NGRAM_RANGE),
                "min_df": WORD_MIN_DF,
                "max_df": WORD_MAX_DF,
                "sublinear_tf": WORD_SUBLINEAR_TF,
                "max_features": WORD_MAX_FEATURES,
            },
            "character_tfidf": {
                "ngram_range": list(CHAR_NGRAM_RANGE),
                "min_df": CHAR_MIN_DF,
                "max_df": CHAR_MAX_DF,
                "sublinear_tf": CHAR_SUBLINEAR_TF,
                "max_features": CHAR_MAX_FEATURES,
            },
            "structural_features": STRUCTURAL_FEATURE_NAMES,
        },
        "leakage_checks": {
            "question_overlap": False,
            "parent_overlap": False,
            "test_used_for_training": False,
        },
        "artifacts": {
            "model": str(PRODUCTION_MODEL_FILE),
            "confusion_matrix": str(CONFUSION_MATRIX_FILE),
            "error_analysis": str(ERROR_FILE),
        },
    }

    with METRICS_FILE.open("w", encoding="utf-8") as f:
        json.dump(
            metrics,
            f,
            indent=2,
            ensure_ascii=False,
        )

    print()
    print("Metrics saved to:")
    print(METRICS_FILE)

    # ----------------------------------------------------------------------
    # Sample predictions
    # ----------------------------------------------------------------------

    print_header("SAMPLE PRODUCTION PREDICTIONS")

    samples = [
        "What is the capital of the country where the Eiffel Tower is located?",
        "Who wrote the song that was performed by the singer who won the award?",
        "What year did the writer of Crazy Little Thing Called Love die?",
        "Who founded the company that acquired the company that made the device?",
        "Where is the city where the author of the book was born located?",
        "What is the population of Germany?",
    ]

    predictions, sample_scores = predict_with_artifact(
        artifact,
        samples,
    )

    for question, prediction, score_row in zip(
        samples,
        predictions,
        sample_scores,
    ):
        ordered = np.sort(score_row)

        if len(ordered) >= 2:
            margin = float(
                ordered[-1] - ordered[-2]
            )
        else:
            margin = float("nan")

        print()
        print(f"Question: {question}")
        print(f"Prediction: {prediction}")
        print(
            f"Decision margin: {margin:.6f}"
        )

    # ----------------------------------------------------------------------
    # Final summary
    # ----------------------------------------------------------------------

    print_header("PRODUCTION HOP CLASSIFIER COMPLETE")

    print(f"Best model              : {best_model_name}")
    print(
        f"Validation Macro F1     : "
        f"{validation_results[best_model_name]['macro_f1']:.4f}"
    )
    print(
        f"Test Macro F1           : "
        f"{test_result['macro_f1']:.4f}"
    )
    print(
        f"Test Accuracy           : "
        f"{test_result['accuracy']:.4f}"
    )
    print(
        f"Exact Hop Accuracy      : "
        f"{exact_accuracy:.4f}"
    )
    print(
        f"Exact/Adjacent Accuracy : "
        f"{adjacent_accuracy:.4f}"
    )

    print()
    print("Production artifact:")
    print(PRODUCTION_MODEL_FILE)

    print()
    print(
        "NEXT STEP:\n"
        "Integrate complexity routing + hop estimation into the "
        "PreQRAG query router, then build the classical query "
        "decomposition and retrieval pipeline."
    )


if __name__ == "__main__":
    main()

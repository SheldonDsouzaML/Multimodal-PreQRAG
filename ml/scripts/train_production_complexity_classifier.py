"""
PreQRAG — Production Classical ML Complexity Classifier

Task
----
Classify a query as:

    simple
    multi-hop

This classifier is the FIRST routing model in the production PreQRAG system.

Architecture
------------
Query
  |
  v
Complexity Classifier
  |
  +---- simple ------> direct retrieval
  |
  +---- multi-hop ---> Hop Estimator ---> multi-hop retrieval

Machine Learning
----------------
Classical ML only.

Features:
    Word TF-IDF
    Character TF-IDF
    Structural linguistic features

Models:
    Logistic Regression
    Balanced Logistic Regression
    Linear SVM
    Balanced Linear SVM
    Complement Naive Bayes

Explicitly NOT used:
    Neural networks
    Transformers
    Embeddings
    SMOTE
    Synthetic examples
    Test-set training

Important
---------
The dataset preparation script is authoritative.

This script:
    LOADS the prepared dataset
    VERIFIES the prepared dataset
    TRAINS models

This script does NOT:
    remove duplicates
    rebalance the dataset
    modify train/validation/test
    train on the test set

Random seed:
    42
"""

from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from pathlib import Path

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
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC


# ============================================================================
# CONFIGURATION
# ============================================================================

RANDOM_SEED = 42

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT_DIR
    / "ml"
    / "data"
    / "processed"
    / "production_query_dataset"
    / "complexity"
)

MODEL_DIR = (
    ROOT_DIR
    / "ml"
    / "models"
    / "production_complexity_classifier"
)

EVALUATION_DIR = MODEL_DIR / "evaluation"

TRAIN_FILE = DATA_DIR / "train.jsonl"
VALIDATION_FILE = DATA_DIR / "validation.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"

PRODUCTION_MODEL_FILE = (
    MODEL_DIR
    / "query_complexity_classifier.pkl"
)

METRICS_FILE = (
    EVALUATION_DIR
    / "metrics.json"
)

CONFUSION_MATRIX_FILE = (
    EVALUATION_DIR
    / "confusion_matrix_test.png"
)

LABELS = [
    "simple",
    "multi-hop",
]


# ============================================================================
# GENERAL UTILITIES
# ============================================================================

def print_section(title: str) -> None:
    print()
    print("=" * 80)
    print(title)
    print("=" * 80)


# ============================================================================
# DATA LOADING
# ============================================================================

def load_jsonl(path: Path) -> list[dict]:

    if not path.exists():
        raise FileNotFoundError(
            f"\nDataset file does not exist:\n{path}\n\n"
            "Run prepare_production_query_dataset.py first."
        )

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON:\n"
                    f"File: {path}\n"
                    f"Line: {line_number}"
                ) from exc

            if "question" not in record:
                raise ValueError(
                    f"Missing 'question' field:\n"
                    f"{path}:{line_number}"
                )

            if "label" not in record:
                raise ValueError(
                    f"Missing 'label' field:\n"
                    f"{path}:{line_number}"
                )

            records.append(record)

    return records


def validate_labels(
    records: list[dict],
    split_name: str,
) -> None:

    labels = {
        record["label"]
        for record in records
    }

    invalid = labels - set(LABELS)

    if invalid:

        raise ValueError(
            f"{split_name} contains invalid labels: "
            f"{sorted(invalid)}"
        )


# ============================================================================
# DATASET DISTRIBUTION
# ============================================================================

def print_distribution(
    records: list[dict],
    split_name: str,
) -> None:

    counts = Counter(
        record["label"]
        for record in records
    )

    total = len(records)

    print()
    print(split_name)
    print("-" * 80)

    for label in LABELS:

        count = counts.get(label, 0)

        percentage = (
            count / total * 100
            if total
            else 0.0
        )

        print(
            f"{label:<12}"
            f"{count:>8,}"
            f" ({percentage:6.2f}%)"
        )

    print(
        f"{'TOTAL':<12}"
        f"{total:>8,}"
    )


# ============================================================================
# LEAKAGE CHECKING
# ============================================================================

def normalize_question_for_leakage(
    question: str,
) -> str:
    """
    Conservative normalization.

    We deliberately DO NOT:
        - remove punctuation
        - remove stopwords
        - stem
        - lemmatize
        - reorder words

    We only:
        - lowercase
        - trim whitespace
        - collapse repeated whitespace
    """

    if question is None:
        return ""

    question = str(question)

    question = question.lower().strip()

    question = re.sub(
        r"\s+",
        " ",
        question,
    )

    return question


def question_set(
    records: list[dict],
) -> set[str]:

    return {
        normalize_question_for_leakage(
            record["question"]
        )
        for record in records
    }


def find_question_overlap(
    records_a: list[dict],
    records_b: list[dict],
) -> set[str]:

    questions_a = question_set(records_a)

    questions_b = question_set(records_b)

    return questions_a & questions_b


def get_parent_ids(
    records: list[dict],
) -> set[str]:

    return {
        str(record["parent_id"])
        for record in records
        if record.get("parent_id") is not None
    }


def check_question_leakage(
    train_records: list[dict],
    validation_records: list[dict],
    test_records: list[dict],
) -> None:

    print_section(
        "CHECKING CROSS-SPLIT QUESTION OVERLAP"
    )

    train_validation = find_question_overlap(
        train_records,
        validation_records,
    )

    train_test = find_question_overlap(
        train_records,
        test_records,
    )

    validation_test = find_question_overlap(
        validation_records,
        test_records,
    )

    print(
        f"train ∩ validation : "
        f"{len(train_validation)}"
    )

    print(
        f"train ∩ test       : "
        f"{len(train_test)}"
    )

    print(
        f"validation ∩ test  : "
        f"{len(validation_test)}"
    )

    overlaps = [
        (
            "train / validation",
            train_validation,
        ),
        (
            "train / test",
            train_test,
        ),
        (
            "validation / test",
            validation_test,
        ),
    ]

    found_overlap = False

    for name, overlap in overlaps:

        if not overlap:
            continue

        found_overlap = True

        print()
        print(
            f"{name} overlapping questions:"
        )

        for question in sorted(overlap)[:20]:
            print(
                f"  {question}"
            )

        if len(overlap) > 20:

            print(
                f"  ... "
                f"{len(overlap) - 20} more"
            )

    if found_overlap:

        raise RuntimeError(
            "\n"
            "QUESTION LEAKAGE DETECTED.\n"
            "\n"
            "The prepared dataset contains questions "
            "shared between train/validation/test.\n"
            "\n"
            "Training has been stopped deliberately.\n"
            "\n"
            "Fix the dataset preparation stage rather "
            "than silently removing records here."
        )

    print()
    print(
        "PASS — No cross-split question overlap."
    )


def check_parent_leakage(
    train_records: list[dict],
    validation_records: list[dict],
    test_records: list[dict],
) -> None:

    print_section(
        "CHECKING MUSIQUE PARENT-LEVEL LEAKAGE"
    )

    train_parents = get_parent_ids(
        train_records
    )

    validation_parents = get_parent_ids(
        validation_records
    )

    test_parents = get_parent_ids(
        test_records
    )

    train_validation = (
        train_parents
        & validation_parents
    )

    train_test = (
        train_parents
        & test_parents
    )

    validation_test = (
        validation_parents
        & test_parents
    )

    print(
        f"train ∩ validation : "
        f"{len(train_validation)}"
    )

    print(
        f"train ∩ test       : "
        f"{len(train_test)}"
    )

    print(
        f"validation ∩ test  : "
        f"{len(validation_test)}"
    )

    if (
        train_validation
        or train_test
        or validation_test
    ):

        raise RuntimeError(
            "MuSiQue parent-level leakage detected."
        )

    print()
    print(
        "PASS — No MuSiQue parent leakage."
    )


# ============================================================================
# STRUCTURAL FEATURES
# ============================================================================

QUESTION_WORDS = [
    "who",
    "what",
    "where",
    "when",
    "which",
    "why",
    "how",
]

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


def count_occurrences(
    text: str,
    word: str,
) -> int:

    return len(
        re.findall(
            rf"\b{re.escape(word)}\b",
            text.lower(),
        )
    )


def extract_structural_features(
    questions: list[str],
) -> csr_matrix:
    """
    Extract classical hand-crafted linguistic features.

    Feature count = 24.
    """

    rows = []

    for question in questions:

        text = str(question)

        lower = text.lower()

        words = re.findall(
            r"\b\w+\b",
            lower,
        )

        word_count = len(words)

        character_count = len(text)

        if word_count > 0:

            average_word_length = (
                sum(
                    len(word)
                    for word in words
                )
                / word_count
            )

            unique_word_ratio = (
                len(set(words))
                / word_count
            )

        else:

            average_word_length = 0.0

            unique_word_ratio = 0.0

        question_marks = text.count("?")

        commas = text.count(",")

        semicolons = text.count(";")

        colons = text.count(":")

        conjunction_count = len(
            re.findall(
                r"\b(and|but|yet)\b",
                lower,
            )
        )

        or_count = count_occurrences(
            text,
            "or",
        )

        who_count = count_occurrences(
            text,
            "who",
        )

        what_count = count_occurrences(
            text,
            "what",
        )

        where_count = count_occurrences(
            text,
            "where",
        )

        which_count = count_occurrences(
            text,
            "which",
        )

        when_count = count_occurrences(
            text,
            "when",
        )

        why_count = count_occurrences(
            text,
            "why",
        )

        how_count = count_occurrences(
            text,
            "how",
        )

        connector_count = sum(
            count_occurrences(
                text,
                word,
            )
            for word in CONNECTOR_WORDS
        )

        relational_count = sum(
            1
            for pattern in RELATIONAL_PATTERNS
            if re.search(
                pattern,
                lower,
            )
        )

        question_ratio = (
            question_marks / word_count
            if word_count
            else 0.0
        )

        connector_ratio = (
            connector_count / word_count
            if word_count
            else 0.0
        )

        digit_count = len(
            re.findall(
                r"\d",
                text,
            )
        )

        uppercase_token_count = len(
            re.findall(
                r"\b[A-Z][A-Z]+\b",
                text,
            )
        )

        parenthesis_count = (
            text.count("(")
            + text.count(")")
        )

        sentence_count = len(
            [
                part
                for part in re.split(
                    r"[.!?]+",
                    text,
                )
                if part.strip()
            ]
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

    return csr_matrix(
        np.asarray(
            rows,
            dtype=np.float64,
        )
    )


# ============================================================================
# TF-IDF FEATURE BUILDING
# ============================================================================

def build_features(
    train_questions: list[str],
    validation_questions: list[str],
    test_questions: list[str],
):
    """
    Fit vectorizers ONLY on training questions.

    Validation and test are transformed using
    those training-fitted vectorizers.
    """

    print_section(
        "BUILDING WORD TF-IDF"
    )

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        max_features=50000,
    )

    x_train_word = (
        word_vectorizer.fit_transform(
            train_questions
        )
    )

    x_validation_word = (
        word_vectorizer.transform(
            validation_questions
        )
    )

    x_test_word = (
        word_vectorizer.transform(
            test_questions
        )
    )

    print(
        f"Train shape:       "
        f"{x_train_word.shape}"
    )

    print(
        f"Validation shape: "
        f"{x_validation_word.shape}"
    )

    print(
        f"Test shape:        "
        f"{x_test_word.shape}"
    )

    print(
        f"Word vocabulary:   "
        f"{len(word_vectorizer.vocabulary_):,}"
    )

    print_section(
        "BUILDING CHARACTER TF-IDF"
    )

    char_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
        max_features=100000,
    )

    x_train_char = (
        char_vectorizer.fit_transform(
            train_questions
        )
    )

    x_validation_char = (
        char_vectorizer.transform(
            validation_questions
        )
    )

    x_test_char = (
        char_vectorizer.transform(
            test_questions
        )
    )

    print(
        f"Train shape:       "
        f"{x_train_char.shape}"
    )

    print(
        f"Validation shape: "
        f"{x_validation_char.shape}"
    )

    print(
        f"Test shape:        "
        f"{x_test_char.shape}"
    )

    print(
        f"Character vocabulary: "
        f"{len(char_vectorizer.vocabulary_):,}"
    )

    print_section(
        "BUILDING STRUCTURAL FEATURES"
    )

    x_train_structural = (
        extract_structural_features(
            train_questions
        )
    )

    x_validation_structural = (
        extract_structural_features(
            validation_questions
        )
    )

    x_test_structural = (
        extract_structural_features(
            test_questions
        )
    )

    print(
        f"Train shape:       "
        f"{x_train_structural.shape}"
    )

    print(
        f"Validation shape: "
        f"{x_validation_structural.shape}"
    )

    print(
        f"Test shape:        "
        f"{x_test_structural.shape}"
    )

    print_section(
        "COMBINING FEATURES"
    )

    x_train = hstack(
        [
            x_train_word,
            x_train_char,
            x_train_structural,
        ],
        format="csr",
    )

    x_validation = hstack(
        [
            x_validation_word,
            x_validation_char,
            x_validation_structural,
        ],
        format="csr",
    )

    x_test = hstack(
        [
            x_test_word,
            x_test_char,
            x_test_structural,
        ],
        format="csr",
    )

    print(
        f"Combined train shape:      "
        f"{x_train.shape}"
    )

    print(
        f"Combined validation shape: "
        f"{x_validation.shape}"
    )

    print(
        f"Combined test shape:       "
        f"{x_test.shape}"
    )

    return (
        x_train,
        x_validation,
        x_test,
        word_vectorizer,
        char_vectorizer,
    )


# ============================================================================
# CLASSICAL MODELS
# ============================================================================

def create_models():

    return {

        "logistic_regression": LogisticRegression(
            C=1.0,
            class_weight=None,
            solver="liblinear",
            max_iter=3000,
            random_state=RANDOM_SEED,
        ),

        "logistic_regression_balanced": LogisticRegression(
            C=1.0,
            class_weight="balanced",
            solver="liblinear",
            max_iter=3000,
            random_state=RANDOM_SEED,
        ),

        "linear_svm": LinearSVC(
            C=1.0,
            class_weight=None,
            max_iter=10000,
            random_state=RANDOM_SEED,
        ),

        "linear_svm_balanced": LinearSVC(
            C=1.0,
            class_weight="balanced",
            max_iter=10000,
            random_state=RANDOM_SEED,
        ),

        "complement_naive_bayes": ComplementNB(
            alpha=0.5
        ),
    }


# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(
    model_name: str,
    model,
    x,
    y,
    split_name: str,
) -> dict:

    predictions = model.predict(x)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    macro_precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print_section(
        f"MODEL: {model_name} — {split_name}"
    )

    print(
        f"Accuracy       : {accuracy:.4f}"
    )

    print(
        f"Macro Precision: "
        f"{macro_precision:.4f}"
    )

    print(
        f"Macro Recall   : "
        f"{macro_recall:.4f}"
    )

    print(
        f"Macro F1       : "
        f"{macro_f1:.4f}"
    )

    print(
        f"Weighted F1    : "
        f"{weighted_f1:.4f}"
    )

    print()
    print("Classification Report")
    print()

    print(
        classification_report(
            y,
            predictions,
            labels=LABELS,
            digits=4,
            zero_division=0,
        )
    )

    return {
        "model_name": model_name,
        "accuracy": float(accuracy),
        "macro_precision": float(
            macro_precision
        ),
        "macro_recall": float(
            macro_recall
        ),
        "macro_f1": float(
            macro_f1
        ),
        "weighted_f1": float(
            weighted_f1
        ),
        "predictions": predictions,
    }


# ============================================================================
# CONFUSION MATRIX
# ============================================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    path: Path,
) -> None:

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    figure, axis = plt.subplots(
        figsize=(7, 6)
    )

    image = axis.imshow(
        matrix
    )

    axis.set_title(
        "PreQRAG Complexity Classifier\n"
        "Test Confusion Matrix"
    )

    axis.set_xlabel(
        "Predicted Label"
    )

    axis.set_ylabel(
        "Actual Label"
    )

    axis.set_xticks(
        range(len(LABELS))
    )

    axis.set_yticks(
        range(len(LABELS))
    )

    axis.set_xticklabels(
        LABELS
    )

    axis.set_yticklabels(
        LABELS
    )

    for row in range(
        len(LABELS)
    ):

        for column in range(
            len(LABELS)
        ):

            axis.text(
                column,
                row,
                str(
                    matrix[
                        row,
                        column
                    ]
                ),
                ha="center",
                va="center",
            )

    figure.colorbar(
        image,
        ax=axis,
    )

    figure.tight_layout()

    figure.savefig(
        path,
        dpi=180,
    )

    plt.close(
        figure
    )


# ============================================================================
# MAIN
# ============================================================================

def main():

    print_section(
        "PreQRAG — Production Classical ML Complexity Classifier"
    )

    print()
    print("Approach:")
    print(
        "TF-IDF + structural linguistic features"
    )
    print(
        "+ classical linear classifiers"
    )

    print()
    print("No neural networks.")
    print("No transformers.")
    print("No embeddings.")
    print("No SMOTE.")
    print("No synthetic examples.")
    print("No test-set training.")
    print("No dataset modification during training.")

    print(
        f"Random seed = {RANDOM_SEED}"
    )

    # ----------------------------------------------------------------------
    # CHECK FILES
    # ----------------------------------------------------------------------

    print_section(
        "CHECKING DATASET FILES"
    )

    required_files = [
        TRAIN_FILE,
        VALIDATION_FILE,
        TEST_FILE,
    ]

    for path in required_files:

        print(path)

        if not path.exists():

            raise FileNotFoundError(
                f"\nRequired dataset missing:\n{path}\n\n"
                "Run:\n"
                "python ml/scripts/"
                "prepare_production_query_dataset.py"
            )

    # ----------------------------------------------------------------------
    # LOAD DATA
    # ----------------------------------------------------------------------

    print_section(
        "LOADING DATASETS"
    )

    train_records = load_jsonl(
        TRAIN_FILE
    )

    validation_records = load_jsonl(
        VALIDATION_FILE
    )

    test_records = load_jsonl(
        TEST_FILE
    )

    validate_labels(
        train_records,
        "TRAIN",
    )

    validate_labels(
        validation_records,
        "VALIDATION",
    )

    validate_labels(
        test_records,
        "TEST",
    )

    print(
        f"Training examples   : "
        f"{len(train_records):,}"
    )

    print(
        f"Validation examples : "
        f"{len(validation_records):,}"
    )

    print(
        f"Test examples       : "
        f"{len(test_records):,}"
    )

    # ----------------------------------------------------------------------
    # DISTRIBUTIONS
    # ----------------------------------------------------------------------

    print_section(
        "DATASET DISTRIBUTION"
    )

    print_distribution(
        train_records,
        "TRAIN",
    )

    print_distribution(
        validation_records,
        "VALIDATION",
    )

    print_distribution(
        test_records,
        "TEST",
    )

    # ----------------------------------------------------------------------
    # LEAKAGE
    # ----------------------------------------------------------------------

    check_question_leakage(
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
    # PREPARE QUESTIONS
    # ----------------------------------------------------------------------

    train_questions = [
        str(record["question"])
        for record in train_records
    ]

    validation_questions = [
        str(record["question"])
        for record in validation_records
    ]

    test_questions = [
        str(record["question"])
        for record in test_records
    ]

    y_train = np.asarray(
        [
            record["label"]
            for record in train_records
        ]
    )

    y_validation = np.asarray(
        [
            record["label"]
            for record in validation_records
        ]
    )

    y_test = np.asarray(
        [
            record["label"]
            for record in test_records
        ]
    )

    # ----------------------------------------------------------------------
    # BUILD FEATURES
    # ----------------------------------------------------------------------

    (
        x_train,
        x_validation,
        x_test,
        word_vectorizer,
        char_vectorizer,
    ) = build_features(
        train_questions,
        validation_questions,
        test_questions,
    )

    # ----------------------------------------------------------------------
    # MODEL COMPARISON
    # ----------------------------------------------------------------------

    print_section(
        "VALIDATION MODEL COMPARISON"
    )

    models = create_models()

    validation_results = []

    for model_name, model in models.items():

        print()
        print(
            f"TRAINING: {model_name}"
        )

        model.fit(
            x_train,
            y_train,
        )

        result = evaluate_model(
            model_name,
            model,
            x_validation,
            y_validation,
            "VALIDATION",
        )

        validation_results.append(
            {
                "model_name": model_name,
                "model": model,
                "accuracy": result["accuracy"],
                "macro_precision": (
                    result["macro_precision"]
                ),
                "macro_recall": (
                    result["macro_recall"]
                ),
                "macro_f1": (
                    result["macro_f1"]
                ),
                "weighted_f1": (
                    result["weighted_f1"]
                ),
            }
        )

    # ----------------------------------------------------------------------
    # COMPARISON TABLE
    # ----------------------------------------------------------------------

    print_section(
        "MODEL COMPARISON"
    )

    print(
        f"{'Model':<38}"
        f"{'Accuracy':>12}"
        f"{'Macro F1':>12}"
    )

    print("-" * 65)

    for result in validation_results:

        print(
            f"{result['model_name']:<38}"
            f"{result['accuracy']:>12.4f}"
            f"{result['macro_f1']:>12.4f}"
        )

    # ----------------------------------------------------------------------
    # BEST MODEL
    # ----------------------------------------------------------------------

    best_result = max(
        validation_results,
        key=lambda result: (
            result["macro_f1"],
            result["accuracy"],
        ),
    )

    best_model_name = (
        best_result["model_name"]
    )

    best_model = (
        best_result["model"]
    )

    print_section(
        "BEST VALIDATION MODEL"
    )

    print(
        f"Model     : "
        f"{best_model_name}"
    )

    print(
        f"Accuracy  : "
        f"{best_result['accuracy']:.4f}"
    )

    print(
        f"Macro F1  : "
        f"{best_result['macro_f1']:.4f}"
    )

    # ----------------------------------------------------------------------
    # FINAL TEST
    # ----------------------------------------------------------------------

    print_section(
        "FINAL TEST EVALUATION"
    )

    test_result = evaluate_model(
        best_model_name,
        best_model,
        x_test,
        y_test,
        "FINAL TEST",
    )

    # ----------------------------------------------------------------------
    # CREATE OUTPUT DIRECTORIES
    # ----------------------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------------------------------
    # CONFUSION MATRIX
    # ----------------------------------------------------------------------

    save_confusion_matrix(
        y_test,
        test_result["predictions"],
        CONFUSION_MATRIX_FILE,
    )

    print()
    print(
        f"Confusion matrix saved to:\n"
        f"{CONFUSION_MATRIX_FILE}"
    )

    # ----------------------------------------------------------------------
    # SAVE PRODUCTION MODEL
    # ----------------------------------------------------------------------

    production_bundle = {
        "model": best_model,

        "word_vectorizer": (
            word_vectorizer
        ),

        "char_vectorizer": (
            char_vectorizer
        ),

        "labels": LABELS,

        "model_name": (
            best_model_name
        ),

        "random_state": (
            RANDOM_SEED
        ),

        "task": (
            "query_complexity_classification"
        ),

        "feature_type": (
            "word_tfidf + "
            "character_tfidf + "
            "structural_linguistic_features"
        ),

        "word_ngram_range": (
            1,
            2,
        ),

        "char_ngram_range": (
            3,
            5,
        ),

        "version": (
            "production_v1"
        ),
    }

    joblib.dump(
        production_bundle,
        PRODUCTION_MODEL_FILE,
        compress=3,
    )

    print()
    print_section(
        "SAVING PRODUCTION PIPELINE"
    )

    print(
        f"Production model saved to:\n"
        f"{PRODUCTION_MODEL_FILE}"
    )

    # ----------------------------------------------------------------------
    # SAVE METRICS
    # ----------------------------------------------------------------------

    comparison_metrics = []

    for result in validation_results:

        comparison_metrics.append(
            {
                "model": (
                    result["model_name"]
                ),
                "accuracy": (
                    result["accuracy"]
                ),
                "macro_precision": (
                    result["macro_precision"]
                ),
                "macro_recall": (
                    result["macro_recall"]
                ),
                "macro_f1": (
                    result["macro_f1"]
                ),
                "weighted_f1": (
                    result["weighted_f1"]
                ),
            }
        )

    metrics = {

        "project": "PreQRAG",

        "task": (
            "production_query_complexity"
        ),

        "random_seed": (
            RANDOM_SEED
        ),

        "dataset": {
            "train": len(
                train_records
            ),
            "validation": len(
                validation_records
            ),
            "test": len(
                test_records
            ),
        },

        "labels": LABELS,

        "validation_model_comparison": (
            comparison_metrics
        ),

        "selected_model": {
            "name": (
                best_model_name
            ),
            "validation_accuracy": (
                best_result["accuracy"]
            ),
            "validation_macro_precision": (
                best_result[
                    "macro_precision"
                ]
            ),
            "validation_macro_recall": (
                best_result[
                    "macro_recall"
                ]
            ),
            "validation_macro_f1": (
                best_result[
                    "macro_f1"
                ]
            ),
            "validation_weighted_f1": (
                best_result[
                    "weighted_f1"
                ]
            ),
        },

        "test": {
            "accuracy": (
                test_result["accuracy"]
            ),
            "macro_precision": (
                test_result[
                    "macro_precision"
                ]
            ),
            "macro_recall": (
                test_result[
                    "macro_recall"
                ]
            ),
            "macro_f1": (
                test_result[
                    "macro_f1"
                ]
            ),
            "weighted_f1": (
                test_result[
                    "weighted_f1"
                ]
            ),
        },

        "features": {
            "word_tfidf": True,
            "character_tfidf": True,
            "structural_features": True,
            "word_ngram_range": [
                1,
                2,
            ],
            "character_ngram_range": [
                3,
                5,
            ],
        },

        "constraints": {
            "neural_networks": False,
            "transformers": False,
            "embeddings": False,
            "smote": False,
            "synthetic_data": False,
            "test_training": False,
        },
    }

    with METRICS_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics,
            file,
            indent=2,
        )

    print(
        f"Metrics saved to:\n"
        f"{METRICS_FILE}"
    )

    # ----------------------------------------------------------------------
    # SAMPLE PREDICTIONS
    # ----------------------------------------------------------------------

    print_section(
        "SAMPLE PREDICTIONS"
    )

    samples = [

        "Who was the president of the United States?",

        "Who was the president of the United States in 1999?",

        "Who was the president of the United States in 1999 and where was he born?",

        "What is the capital of the country where the Eiffel Tower is located?",

        "Who wrote the song that was performed by the singer who won the award?",

        "What year did the writer of Crazy Little Thing Called Love die?",

        "What is the population of Germany?",

        "Who founded Microsoft?",
    ]

    sample_word = (
        word_vectorizer.transform(
            samples
        )
    )

    sample_char = (
        char_vectorizer.transform(
            samples
        )
    )

    sample_structural = (
        extract_structural_features(
            samples
        )
    )

    sample_features = hstack(
        [
            sample_word,
            sample_char,
            sample_structural,
        ],
        format="csr",
    )

    sample_predictions = (
        best_model.predict(
            sample_features
        )
    )

    for question, prediction in zip(
        samples,
        sample_predictions,
    ):

        print()
        print(
            f"Question: {question}"
        )

        print(
            f"Prediction: {prediction}"
        )

    # ----------------------------------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------------------------------

    print_section(
        "PRODUCTION COMPLEXITY CLASSIFIER COMPLETE"
    )

    print(
        f"Best model              : "
        f"{best_model_name}"
    )

    print(
        f"Validation Macro F1     : "
        f"{best_result['macro_f1']:.4f}"
    )

    print(
        f"Test Macro F1           : "
        f"{test_result['macro_f1']:.4f}"
    )

    print(
        f"Test Accuracy           : "
        f"{test_result['accuracy']:.4f}"
    )

    print()
    print(
        "Production artifact:"
    )

    print(
        PRODUCTION_MODEL_FILE
    )

    print()
    print(
        "This model is now the complexity-routing "
        "component of PreQRAG."
    )


# ============================================================================
# ENTRY POINT
# ============================================================================

if __name__ == "__main__":
    main()
"""
PreQRAG — MuSiQue Hop Classifier Error Analysis

Classical ML:
    Word TF-IDF
    +
    Character TF-IDF
    ->
    Linear SVM

IMPORTANT:
The vectorizers are loaded from the production model.
They are NEVER refitted on the test set.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import hstack
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

TEST_FILE = (
    ROOT
    / "ml"
    / "data"
    / "processed"
    / "musique_hop_classifier"
    / "test.jsonl"
)

MODEL_FILE = (
    ROOT
    / "ml"
    / "models"
    / "musique_hop_classifier"
    / "query_hop_classifier.pkl"
)

OUTPUT_DIR = (
    ROOT
    / "ml"
    / "models"
    / "musique_hop_classifier"
    / "error_analysis"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD TEST DATA
# ============================================================

def load_test_data():

    questions = []
    labels = []
    parent_ids = []
    records = []

    with TEST_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line in file:

            item = json.loads(line)

            questions.append(
                item["question"]
            )

            labels.append(
                item["label"]
            )

            parent_ids.append(
                item.get("parent_id")
            )

            records.append(item)

    return (
        questions,
        labels,
        parent_ids,
        records
    )


# ============================================================
# LOAD PRODUCTION ARTIFACT
# ============================================================

def load_production_model():

    artifact = joblib.load(
        MODEL_FILE
    )

    if not isinstance(artifact, dict):

        raise TypeError(
            "Production model artifact "
            "is not a dictionary."
        )

    required_keys = {
        "model",
        "word_vectorizer",
        "char_vectorizer",
        "labels",
    }

    missing = (
        required_keys
        - set(artifact.keys())
    )

    if missing:

        raise KeyError(
            f"Production artifact is missing: "
            f"{sorted(missing)}"
        )

    model = artifact["model"]

    word_vectorizer = (
        artifact["word_vectorizer"]
    )

    char_vectorizer = (
        artifact["char_vectorizer"]
    )

    labels = artifact["labels"]

    return (
        model,
        word_vectorizer,
        char_vectorizer,
        labels
    )


# ============================================================
# FEATURE TRANSFORMATION
# ============================================================

def transform_questions(
    questions,
    word_vectorizer,
    char_vectorizer,
):

    print(
        "\nTransforming test questions..."
    )

    # IMPORTANT:
    # transform() only.
    # NEVER fit_transform() here.

    word_features = (
        word_vectorizer.transform(
            questions
        )
    )

    print(
        f"Word features: "
        f"{word_features.shape}"
    )

    char_features = (
        char_vectorizer.transform(
            questions
        )
    )

    print(
        f"Character features: "
        f"{char_features.shape}"
    )

    combined_features = hstack(
        [
            word_features,
            char_features,
        ],
        format="csr"
    )

    print(
        f"Combined features: "
        f"{combined_features.shape}"
    )

    return combined_features


# ============================================================
# ERROR ANALYSIS
# ============================================================

def build_error_records(
    records,
    predictions,
):

    errors = []

    for record, prediction in zip(
        records,
        predictions
    ):

        actual = record["label"]

        if actual != prediction:

            error = dict(record)

            error["prediction"] = (
                prediction
            )

            error["correct"] = False

            errors.append(error)

    return errors


# ============================================================
# PER-CLASS ANALYSIS
# ============================================================

def analyze_classes(
    y_true,
    y_pred,
):

    labels = [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]

    print(
        "\n"
        + "=" * 70
    )

    print(
        "PER-CLASS ERROR ANALYSIS"
    )

    print(
        "=" * 70
    )

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=labels
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        "Rows = Actual"
    )

    print(
        "Columns = Predicted"
    )

    print(
        "\n",
        matrix
    )

    print(
        "\nClass performance:"
    )

    for i, label in enumerate(labels):

        actual_count = matrix[
            i
        ].sum()

        correct = matrix[
            i, i
        ]

        predicted_count = matrix[
            :, i
        ].sum()

        recall = (
            correct / actual_count
            if actual_count
            else 0
        )

        precision = (
            correct / predicted_count
            if predicted_count
            else 0
        )

        print(
            f"{label:8s} "
            f"actual={actual_count:5d} "
            f"correct={correct:5d} "
            f"precision={precision:.3f} "
            f"recall={recall:.3f}"
        )


# ============================================================
# CONFUSION PATTERNS
# ============================================================

def analyze_confusion_patterns(
    y_true,
    y_pred,
):

    labels = [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]

    pairs = Counter()

    for actual, prediction in zip(
        y_true,
        y_pred
    ):

        if actual != prediction:

            pairs[
                (actual, prediction)
            ] += 1

    print(
        "\n"
        + "=" * 70
    )

    print(
        "MOST COMMON MISCLASSIFICATIONS"
    )

    print(
        "=" * 70
    )

    for (
        (actual, prediction),
        count
    ) in pairs.most_common():

        print(
            f"{actual:8s} -> "
            f"{prediction:8s}: "
            f"{count:,}"
        )


# ============================================================
# SAVE ERRORS
# ============================================================

def save_errors(errors):

    output_file = (
        OUTPUT_DIR
        / "misclassified_examples.jsonl"
    )

    with output_file.open(
        "w",
        encoding="utf-8"
    ) as file:

        for error in errors:

            file.write(
                json.dumps(
                    error,
                    ensure_ascii=False
                )
                + "\n"
            )

    return output_file


# ============================================================
# MAIN
# ============================================================

def main():

    print(
        "=" * 70
    )

    print(
        "PreQRAG — MuSiQue Hop Classifier "
        "Error Analysis"
    )

    print(
        "=" * 70
    )

    # --------------------------------------------------------
    # Load test dataset
    # --------------------------------------------------------

    print(
        "\nLoading test dataset..."
    )

    (
        questions,
        y_true,
        parent_ids,
        records
    ) = load_test_data()

    print(
        f"Test examples: "
        f"{len(questions):,}"
    )

    # --------------------------------------------------------
    # Load production artifact
    # --------------------------------------------------------

    print(
        "\nLoading production model..."
    )

    (
        model,
        word_vectorizer,
        char_vectorizer,
        labels
    ) = load_production_model()

    print(
        "Model: "
        f"{type(model).__name__}"
    )

    print(
        "Labels: "
        f"{labels}"
    )

    print(
        "Word vocabulary: "
        f"{len(word_vectorizer.vocabulary_):,}"
    )

    print(
        "Character vocabulary: "
        f"{len(char_vectorizer.vocabulary_):,}"
    )

    # --------------------------------------------------------
    # Transform test data
    # --------------------------------------------------------

    X_test = transform_questions(
        questions,
        word_vectorizer,
        char_vectorizer
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    print(
        "\nGenerating predictions..."
    )

    y_pred = model.predict(
        X_test
    )

    # --------------------------------------------------------
    # Overall metrics
    # --------------------------------------------------------

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "TEST PERFORMANCE"
    )

    print(
        "=" * 70
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"Macro F1 : {macro_f1:.4f}"
    )

    # --------------------------------------------------------
    # Classification report
    # --------------------------------------------------------

    print(
        "\nClassification Report\n"
    )

    print(
        classification_report(
            y_true,
            y_pred,
            labels=[
                "1-hop",
                "2-hop",
                "3-hop",
                "4-hop",
            ],
            zero_division=0
        )
    )

    # --------------------------------------------------------
    # Class analysis
    # --------------------------------------------------------

    analyze_classes(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Confusion patterns
    # --------------------------------------------------------

    analyze_confusion_patterns(
        y_true,
        y_pred
    )

    # --------------------------------------------------------
    # Misclassified examples
    # --------------------------------------------------------

    errors = build_error_records(
        records,
        y_pred
    )

    error_file = save_errors(
        errors
    )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "ERROR SUMMARY"
    )

    print(
        "=" * 70
    )

    print(
        f"Total test examples : "
        f"{len(records):,}"
    )

    print(
        f"Correct predictions  : "
        f"{len(records) - len(errors):,}"
    )

    print(
        f"Misclassified        : "
        f"{len(errors):,}"
    )

    print(
        f"Error rate           : "
        f"{len(errors) / len(records):.2%}"
    )

    print(
        "\nMisclassified examples saved to:"
    )

    print(
        error_file
    )

    # --------------------------------------------------------
    # Show representative errors
    # --------------------------------------------------------

    print(
        "\n"
        + "=" * 70
    )

    print(
        "REPRESENTATIVE ERRORS"
    )

    print(
        "=" * 70
    )

    for i, error in enumerate(
        errors[:20],
        start=1
    ):

        print(
            f"\n{i}. "
            f"Actual: {error['label']} | "
            f"Predicted: {error['prediction']}"
        )

        print(
            f"Question: "
            f"{error['question']}"
        )

    print(
        "\n"
        + "=" * 70
    )

    print(
        "ERROR ANALYSIS COMPLETE"
    )

    print(
        "=" * 70
    )


if __name__ == "__main__":

    main()
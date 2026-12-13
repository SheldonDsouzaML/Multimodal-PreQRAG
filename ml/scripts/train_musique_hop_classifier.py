"""
PreQRAG — Classical MuSiQue Hop Classifier

Goal:
    Predict whether a question requires:
        1 hop
        2 hops
        3 hops
        4 hops

Approach:
    Classical NLP
        -> TF-IDF word features
        -> TF-IDF character features
        -> Linear classifiers

Models compared:
    1. Logistic Regression
    2. Linear SVM
    3. Complement Naive Bayes

Primary model-selection metric:
    Macro F1

Why Macro F1?
    The classes are not equally distributed, especially 4-hop.
    Accuracy alone can hide poor minority-class performance.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scipy.sparse import hstack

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


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    ROOT
    / "ml"
    / "data"
    / "processed"
    / "musique_hop_classifier"
)

MODEL_DIR = (
    ROOT
    / "ml"
    / "models"
    / "musique_hop_classifier"
)

EVALUATION_DIR = MODEL_DIR / "evaluation"


# ============================================================
# CONFIGURATION
# ============================================================

LABELS = [
    "1-hop",
    "2-hop",
    "3-hop",
    "4-hop",
]

RANDOM_STATE = 42


# Word TF-IDF
WORD_NGRAM_RANGE = (1, 2)

WORD_MIN_DF = 2

WORD_MAX_DF = 0.95

WORD_MAX_FEATURES = 100_000


# Character TF-IDF
CHAR_NGRAM_RANGE = (3, 5)

CHAR_MIN_DF = 2

CHAR_MAX_DF = 0.95

CHAR_MAX_FEATURES = 100_000


# ============================================================
# DATA LOADING
# ============================================================

def load_jsonl(path: Path):
    """
    Load questions and labels from JSONL.
    """

    texts = []
    labels = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if not line:
                continue

            item = json.loads(line)

            texts.append(
                item["question"]
            )

            labels.append(
                item["label"]
            )

    return texts, labels


# ============================================================
# DATASET SUMMARY
# ============================================================

def print_distribution(
    name,
    labels,
):

    print()
    print("=" * 70)
    print(f"{name} DISTRIBUTION")
    print("=" * 70)

    total = len(labels)

    for label in LABELS:

        count = labels.count(label)

        percentage = (
            count / total * 100
            if total
            else 0
        )

        print(
            f"{label:<10}"
            f"{count:>8,}"
            f" ({percentage:>6.2f}%)"
        )

    print(
        f"{'Total':<10}"
        f"{total:>8,}"
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate_model(
    name,
    model,
    X,
    y,
):

    predictions = model.predict(X)

    accuracy = accuracy_score(
        y,
        predictions,
    )

    precision = precision_score(
        y,
        predictions,
        average="macro",
        zero_division=0,
    )

    recall = recall_score(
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

    print()
    print("=" * 70)
    print(f"MODEL: {name}")
    print("=" * 70)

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

    print()
    print("Classification Report")
    print()

    print(
        classification_report(
            y,
            predictions,
            labels=LABELS,
            zero_division=0,
        )
    )

    metrics = {
        "accuracy": accuracy,
        "precision_macro": precision,
        "recall_macro": recall,
        "macro_f1": macro_f1,
        "predictions": predictions,
    }

    return metrics


# ============================================================
# CONFUSION MATRIX
# ============================================================

def save_confusion_matrix(
    y_true,
    y_pred,
    path,
):

    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )

    figure, axis = plt.subplots(
        figsize=(8, 7)
    )

    image = axis.imshow(
        matrix
    )

    axis.set_title(
        "MuSiQue Hop Classifier — Confusion Matrix"
    )

    axis.set_xlabel(
        "Predicted Label"
    )

    axis.set_ylabel(
        "True Label"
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

    for i in range(
        len(LABELS)
    ):

        for j in range(
            len(LABELS)
        ):

            axis.text(
                j,
                i,
                str(matrix[i, j]),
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
        dpi=200,
    )

    plt.close(
        figure
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "PreQRAG — Classical MuSiQue Hop Classifier"
    )
    print("=" * 70)

    print()
    print(
        "Machine Learning approach:"
    )

    print(
        "TF-IDF + classical linear classifiers"
    )

    print()
    print(
        "No neural networks."
    )

    print(
        "No transformers."
    )

    print(
        "No embeddings."
    )

    print(
        "No SMOTE."
    )

    # --------------------------------------------------------
    # Create directories
    # --------------------------------------------------------

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print()
    print(
        "Loading datasets..."
    )

    train_texts, train_labels = load_jsonl(
        DATA_DIR / "train.jsonl"
    )

    validation_texts, validation_labels = load_jsonl(
        DATA_DIR / "validation.jsonl"
    )

    test_texts, test_labels = load_jsonl(
        DATA_DIR / "test.jsonl"
    )

    print(
        f"Training examples   : {len(train_texts):,}"
    )

    print(
        f"Validation examples : {len(validation_texts):,}"
    )

    print(
        f"Test examples       : {len(test_texts):,}"
    )

    print_distribution(
        "TRAINING",
        train_labels,
    )

    print_distribution(
        "VALIDATION",
        validation_labels,
    )

    print_distribution(
        "TEST",
        test_labels,
    )

    # --------------------------------------------------------
    # TF-IDF WORD FEATURES
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "BUILDING WORD TF-IDF"
    )
    print("=" * 70)

    word_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="word",
        ngram_range=WORD_NGRAM_RANGE,
        min_df=WORD_MIN_DF,
        max_df=WORD_MAX_DF,
        max_features=WORD_MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train_word = word_vectorizer.fit_transform(
        train_texts
    )

    X_validation_word = word_vectorizer.transform(
        validation_texts
    )

    X_test_word = word_vectorizer.transform(
        test_texts
    )

    print(
        "Train shape:",
        X_train_word.shape,
    )

    print(
        "Validation shape:",
        X_validation_word.shape,
    )

    print(
        "Test shape:",
        X_test_word.shape,
    )

    print(
        "Word vocabulary:",
        len(word_vectorizer.vocabulary_),
    )

    # --------------------------------------------------------
    # TF-IDF CHARACTER FEATURES
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "BUILDING CHARACTER TF-IDF"
    )
    print("=" * 70)

    char_vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        analyzer="char",
        ngram_range=CHAR_NGRAM_RANGE,
        min_df=CHAR_MIN_DF,
        max_df=CHAR_MAX_DF,
        max_features=CHAR_MAX_FEATURES,
        sublinear_tf=True,
        dtype=np.float32,
    )

    X_train_char = char_vectorizer.fit_transform(
        train_texts
    )

    X_validation_char = char_vectorizer.transform(
        validation_texts
    )

    X_test_char = char_vectorizer.transform(
        test_texts
    )

    print(
        "Train shape:",
        X_train_char.shape,
    )

    print(
        "Validation shape:",
        X_validation_char.shape,
    )

    print(
        "Test shape:",
        X_test_char.shape,
    )

    print(
        "Character vocabulary:",
        len(char_vectorizer.vocabulary_),
    )

    # --------------------------------------------------------
    # COMBINE FEATURES
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "COMBINING WORD + CHARACTER FEATURES"
    )
    print("=" * 70)

    X_train = hstack(
        [
            X_train_word,
            X_train_char,
        ],
        format="csr",
    )

    X_validation = hstack(
        [
            X_validation_word,
            X_validation_char,
        ],
        format="csr",
    )

    X_test = hstack(
        [
            X_test_word,
            X_test_char,
        ],
        format="csr",
    )

    print(
        "Combined train shape:",
        X_train.shape,
    )

    print(
        "Combined validation shape:",
        X_validation.shape,
    )

    print(
        "Combined test shape:",
        X_test.shape,
    )

    # --------------------------------------------------------
    # MODEL DEFINITIONS
    # --------------------------------------------------------

    models = {

        "logistic_regression":
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                solver="lbfgs",
                random_state=RANDOM_STATE,
            ),

        "linear_svm":
            LinearSVC(
                C=1.0,
                class_weight="balanced",
                max_iter=5000,
                random_state=RANDOM_STATE,
            ),

        "complement_naive_bayes":
            ComplementNB(
                alpha=0.5,
            ),
    }

    # --------------------------------------------------------
    # TRAIN AND VALIDATE
    # --------------------------------------------------------

    results = {}

    best_model_name = None

    best_model = None

    best_f1 = -1.0

    for name, model in models.items():

        print()
        print("=" * 70)

        print(
            f"TRAINING: {name}"
        )

        print("=" * 70)

        model.fit(
            X_train,
            train_labels,
        )

        metrics = evaluate_model(
            name,
            model,
            X_validation,
            validation_labels,
        )

        results[name] = {
            "accuracy":
                metrics["accuracy"],

            "precision_macro":
                metrics["precision_macro"],

            "recall_macro":
                metrics["recall_macro"],

            "macro_f1":
                metrics["macro_f1"],
        }

        if (
            metrics["macro_f1"]
            > best_f1
        ):

            best_f1 = (
                metrics["macro_f1"]
            )

            best_model_name = name

            best_model = model

    # --------------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "MODEL COMPARISON"
    )
    print("=" * 70)

    print()

    print(
        f"{'Model':<28}"
        f"{'Accuracy':>12}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'Macro F1':>12}"
    )

    print("-" * 76)

    for name, metrics in results.items():

        print(
            f"{name:<28}"
            f"{metrics['accuracy']:>12.4f}"
            f"{metrics['precision_macro']:>12.4f}"
            f"{metrics['recall_macro']:>12.4f}"
            f"{metrics['macro_f1']:>12.4f}"
        )

    print()
    print(
        f"BEST MODEL: {best_model_name}"
    )

    print(
        f"BEST VALIDATION MACRO F1: "
        f"{best_f1:.4f}"
    )

    # --------------------------------------------------------
    # FINAL TEST
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "FINAL TEST EVALUATION"
    )
    print("=" * 70)

    test_metrics = evaluate_model(
        best_model_name,
        best_model,
        X_test,
        test_labels,
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    test_predictions = test_metrics[
        "predictions"
    ]

    confusion_path = (
        EVALUATION_DIR
        / "confusion_matrix_test.png"
    )

    save_confusion_matrix(
        test_labels,
        test_predictions,
        confusion_path,
    )

    print()
    print(
        "Confusion matrix saved to:"
    )

    print(
        confusion_path
    )

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    production_pipeline = {

        "model":
            best_model,

        "word_vectorizer":
            word_vectorizer,

        "char_vectorizer":
            char_vectorizer,

        "labels":
            LABELS,

        "model_name":
            best_model_name,

        "random_state":
            RANDOM_STATE,

        "word_ngram_range":
            WORD_NGRAM_RANGE,

        "char_ngram_range":
            CHAR_NGRAM_RANGE,

    }

    model_path = (
        MODEL_DIR
        / "query_hop_classifier.pkl"
    )

    print()
    print(
        "=" * 70
    )

    print(
        "SAVING PRODUCTION MODEL"
    )

    print(
        "=" * 70
    )

    with model_path.open(
        "wb"
    ) as file:

        pickle.dump(
            production_pipeline,
            file,
            protocol=pickle.HIGHEST_PROTOCOL,
        )

    print()
    print(
        "Production model saved to:"
    )

    print(
        model_path
    )

    # --------------------------------------------------------
    # SAVE METRICS
    # --------------------------------------------------------

    metrics_path = (
        EVALUATION_DIR
        / "metrics.json"
    )

    metrics_output = {

        "best_model":
            best_model_name,

        "validation": {
            name: metrics
            for name, metrics
            in results.items()
        },

        "test": {

            "accuracy":
                test_metrics[
                    "accuracy"
                ],

            "precision_macro":
                test_metrics[
                    "precision_macro"
                ],

            "recall_macro":
                test_metrics[
                    "recall_macro"
                ],

            "macro_f1":
                test_metrics[
                    "macro_f1"
                ],
        },

        "configuration": {

            "word_ngram_range":
                WORD_NGRAM_RANGE,

            "char_ngram_range":
                CHAR_NGRAM_RANGE,

            "word_min_df":
                WORD_MIN_DF,

            "char_min_df":
                CHAR_MIN_DF,

            "word_max_features":
                WORD_MAX_FEATURES,

            "char_max_features":
                CHAR_MAX_FEATURES,

            "random_state":
                RANDOM_STATE,

            "class_weight":
                "balanced",

        },
    }

    with metrics_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metrics_output,
            file,
            indent=2,
        )

    print()
    print(
        "Metrics saved to:"
    )

    print(
        metrics_path
    )

    # --------------------------------------------------------
    # SAMPLE PREDICTIONS
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "SAMPLE PREDICTIONS"
    )
    print("=" * 70)

    samples = [

        "Who was the president of the United States?",

        "Who was the president of the United States in 1999?",

        "Who was the president of the United States in 1999 and where was he born?",

        "What is the capital of the country where the Eiffel Tower is located?",

        "Who wrote the song that was performed by the singer who won the award?",

        "What year did the writer of Crazy Little Thing Called Love die?",
    ]

    for question in samples:

        word_features = (
            word_vectorizer.transform(
                [question]
            )
        )

        char_features = (
            char_vectorizer.transform(
                [question]
            )
        )

        features = hstack(
            [
                word_features,
                char_features,
            ],
            format="csr",
        )

        prediction = (
            best_model.predict(
                features
            )[0]
        )

        print()
        print(
            f"Question: {question}"
        )

        print(
            f"Prediction: {prediction}"
        )

    # --------------------------------------------------------
    # COMPLETE
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "CLASSICAL ML TRAINING COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "Best model:",
        best_model_name,
    )

    print(
        f"Validation Macro F1: "
        f"{best_f1:.4f}"
    )

    print(
        f"Test Macro F1: "
        f"{test_metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":

    main()
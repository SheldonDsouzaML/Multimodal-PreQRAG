"""
PreQRAG — Classical MuSiQue Hop Classifier V2

Approach:
    Word TF-IDF
    + Character TF-IDF
    + Handcrafted structural features
    + Classical linear classifiers

Models:
    1. Logistic Regression
    2. Linear SVM
    3. Complement Naive Bayes

No:
    Neural networks
    Transformers
    Embeddings
    SMOTE

Selection metric:
    Validation Macro F1

Final evaluation:
    Untouched test set
"""

from __future__ import annotations

import json
import re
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
# PATHS
# ============================================================================

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "ml" / "data" / "processed" / "musique_hop_classifier"

MODEL_DIR = BASE_DIR / "ml" / "models" / "musique_hop_classifier_v2"

EVALUATION_DIR = MODEL_DIR / "evaluation"


TRAIN_FILE = DATA_DIR / "train.jsonl"
VALIDATION_FILE = DATA_DIR / "validation.jsonl"
TEST_FILE = DATA_DIR / "test.jsonl"


RANDOM_STATE = 42


# ============================================================================
# DATA LOADING
# ============================================================================

def load_jsonl(path: Path):
    questions = []
    labels = []
    parent_ids = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)

            questions.append(item["question"])
            labels.append(item["label"])
            parent_ids.append(item.get("parent_id"))

    return questions, labels, parent_ids


# ============================================================================
# DUPLICATE REMOVAL
# ============================================================================

def normalize_question(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def remove_cross_split_duplicates(
    train_questions,
    train_labels,
    train_parent_ids,
    validation_questions,
    validation_labels,
    validation_parent_ids,
    test_questions,
    test_labels,
    test_parent_ids,
):
    """
    Remove exact normalized question overlap across splits.

    Priority:
        Train > Validation > Test

    This ensures the final test set contains questions unseen
    during training or validation.
    """

    train_set = {
        normalize_question(q)
        for q in train_questions
    }

    validation_set = {
        normalize_question(q)
        for q in validation_questions
    }

    # Remove train questions from validation.
    filtered_validation = [
        (q, y, p)
        for q, y, p in zip(
            validation_questions,
            validation_labels,
            validation_parent_ids,
        )
        if normalize_question(q) not in train_set
    ]

    validation_questions = [x[0] for x in filtered_validation]
    validation_labels = [x[1] for x in filtered_validation]
    validation_parent_ids = [x[2] for x in filtered_validation]

    # Remove train + validation questions from test.
    forbidden_test = train_set | {
        normalize_question(q)
        for q in validation_questions
    }

    filtered_test = [
        (q, y, p)
        for q, y, p in zip(
            test_questions,
            test_labels,
            test_parent_ids,
        )
        if normalize_question(q) not in forbidden_test
    ]

    test_questions = [x[0] for x in filtered_test]
    test_labels = [x[1] for x in filtered_test]
    test_parent_ids = [x[2] for x in filtered_test]

    return (
        train_questions,
        train_labels,
        train_parent_ids,
        validation_questions,
        validation_labels,
        validation_parent_ids,
        test_questions,
        test_labels,
        test_parent_ids,
    )


# ============================================================================
# STRUCTURAL FEATURES
# ============================================================================

QUESTION_WORDS = [
    "who",
    "what",
    "which",
    "where",
    "when",
    "why",
    "how",
]


def count_word(text: str, word: str) -> int:
    return len(
        re.findall(
            rf"\b{re.escape(word)}\b",
            text.lower(),
        )
    )


def extract_structural_features(texts):
    """
    Extract interpretable numerical features.

    These features intentionally describe question structure,
    not semantic knowledge.
    """

    features = []

    for text in texts:

        lower = text.lower()

        words = re.findall(r"\b\w+\b", lower)

        word_count = len(words)

        character_count = len(text)

        unique_word_count = len(set(words))

        if word_count > 0:
            avg_word_length = (
                sum(len(w) for w in words) / word_count
            )
        else:
            avg_word_length = 0.0

        question_mark_count = text.count("?")
        comma_count = text.count(",")

        and_count = count_word(text, "and")
        or_count = count_word(text, "or")

        who_count = count_word(text, "who")
        what_count = count_word(text, "what")
        which_count = count_word(text, "which")
        where_count = count_word(text, "where")
        when_count = count_word(text, "when")
        why_count = count_word(text, "why")
        how_count = count_word(text, "how")

        that_count = count_word(text, "that")

        # Common relational / multi-hop constructions.
        relational_patterns = [
            r"\bwhere\b",
            r"\bwho\b",
            r"\bthat\b",
            r"\bwhich\b",
            r"\bwhose\b",
            r"\bwhere\s+the\b",
            r"\bwho\s+was\b",
            r"\bwho\s+is\b",
            r"\bwhat\s+was\b",
            r"\bwhat\s+is\b",
        ]

        relative_clause_count = sum(
            len(re.findall(pattern, lower))
            for pattern in relational_patterns
        )

        question_word_count = (
            who_count
            + what_count
            + which_count
            + where_count
            + when_count
            + why_count
            + how_count
        )

        if word_count > 0:
            question_word_ratio = (
                question_word_count / word_count
            )
            clause_marker_ratio = (
                relative_clause_count / word_count
            )
        else:
            question_word_ratio = 0.0
            clause_marker_ratio = 0.0

        features.append(
            [
                character_count,
                word_count,
                unique_word_count,
                avg_word_length,
                question_mark_count,
                comma_count,
                and_count,
                or_count,
                who_count,
                what_count,
                which_count,
                where_count,
                when_count,
                why_count,
                how_count,
                that_count,
                relative_clause_count,
                question_word_count,
                question_word_ratio,
                clause_marker_ratio,
            ]
        )

    return np.asarray(features, dtype=np.float32)


# ============================================================================
# FEATURE BUILDING
# ============================================================================

def build_tfidf_features(
    train_questions,
    validation_questions,
    test_questions,
):
    print()
    print("=" * 76)
    print("BUILDING WORD TF-IDF")
    print("=" * 76)

    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        strip_accents="unicode",
    )

    X_train_word = word_vectorizer.fit_transform(
        train_questions
    )

    X_validation_word = word_vectorizer.transform(
        validation_questions
    )

    X_test_word = word_vectorizer.transform(
        test_questions
    )

    print(
        f"Train shape:       {X_train_word.shape}"
    )

    print(
        f"Validation shape:  {X_validation_word.shape}"
    )

    print(
        f"Test shape:        {X_test_word.shape}"
    )

    print(
        f"Word vocabulary:   {len(word_vectorizer.vocabulary_):,}"
    )

    print()
    print("=" * 76)
    print("BUILDING CHARACTER TF-IDF")
    print("=" * 76)

    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=3,
        max_features=100_000,
        sublinear_tf=True,
    )

    X_train_char = char_vectorizer.fit_transform(
        train_questions
    )

    X_validation_char = char_vectorizer.transform(
        validation_questions
    )

    X_test_char = char_vectorizer.transform(
        test_questions
    )

    print(
        f"Train shape:       {X_train_char.shape}"
    )

    print(
        f"Validation shape:  {X_validation_char.shape}"
    )

    print(
        f"Test shape:        {X_test_char.shape}"
    )

    print(
        f"Character vocabulary: {len(char_vectorizer.vocabulary_):,}"
    )

    print()
    print("=" * 76)
    print("BUILDING STRUCTURAL FEATURES")
    print("=" * 76)

    X_train_struct = extract_structural_features(
        train_questions
    )

    X_validation_struct = extract_structural_features(
        validation_questions
    )

    X_test_struct = extract_structural_features(
        test_questions
    )

    print(
        f"Train shape:       {X_train_struct.shape}"
    )

    print(
        f"Validation shape:  {X_validation_struct.shape}"
    )

    print(
        f"Test shape:        {X_test_struct.shape}"
    )

    # Convert structural features into sparse matrices.
    X_train_struct = csr_matrix(X_train_struct)
    X_validation_struct = csr_matrix(X_validation_struct)
    X_test_struct = csr_matrix(X_test_struct)

    print()
    print("=" * 76)
    print("COMBINING FEATURES")
    print("=" * 76)

    X_train = hstack(
        [
            X_train_word,
            X_train_char,
            X_train_struct,
        ],
        format="csr",
    )

    X_validation = hstack(
        [
            X_validation_word,
            X_validation_char,
            X_validation_struct,
        ],
        format="csr",
    )

    X_test = hstack(
        [
            X_test_word,
            X_test_char,
            X_test_struct,
        ],
        format="csr",
    )

    print(
        f"Combined train shape:      {X_train.shape}"
    )

    print(
        f"Combined validation shape: {X_validation.shape}"
    )

    print(
        f"Combined test shape:       {X_test.shape}"
    )

    return (
        X_train,
        X_validation,
        X_test,
        word_vectorizer,
        char_vectorizer,
    )


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(model, X, y, model_name):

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

    weighted_f1 = f1_score(
        y,
        predictions,
        average="weighted",
        zero_division=0,
    )

    print()
    print("=" * 76)
    print(f"MODEL: {model_name}")
    print("=" * 76)

    print(f"Accuracy       : {accuracy:.4f}")
    print(f"Macro Precision: {precision:.4f}")
    print(f"Macro Recall   : {recall:.4f}")
    print(f"Macro F1       : {macro_f1:.4f}")
    print(f"Weighted F1    : {weighted_f1:.4f}")

    print()
    print("Classification Report")
    print()

    print(
        classification_report(
            y,
            predictions,
            digits=4,
            zero_division=0,
        )
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "predictions": predictions,
    }


# ============================================================================
# MAIN
# ============================================================================

def main():

    print("=" * 76)
    print("PreQRAG — Classical MuSiQue Hop Classifier V2")
    print("=" * 76)

    print()
    print("Approach:")
    print("TF-IDF + structural linguistic features")
    print(" + classical classifiers")
    print()
    print("No neural networks.")
    print("No transformers.")
    print("No embeddings.")
    print("No SMOTE.")

    # ------------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("LOADING DATASETS")
    print("=" * 76)

    (
        train_questions,
        train_labels,
        train_parent_ids,
    ) = load_jsonl(TRAIN_FILE)

    (
        validation_questions,
        validation_labels,
        validation_parent_ids,
    ) = load_jsonl(VALIDATION_FILE)

    (
        test_questions,
        test_labels,
        test_parent_ids,
    ) = load_jsonl(TEST_FILE)

    print(f"Training examples   : {len(train_questions):,}")
    print(f"Validation examples : {len(validation_questions):,}")
    print(f"Test examples       : {len(test_questions):,}")

    # ------------------------------------------------------------------------
    # Duplicate leakage removal
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("CHECKING CROSS-SPLIT DUPLICATES")
    print("=" * 76)

    original_validation_count = len(validation_questions)
    original_test_count = len(test_questions)

    (
        train_questions,
        train_labels,
        train_parent_ids,
        validation_questions,
        validation_labels,
        validation_parent_ids,
        test_questions,
        test_labels,
        test_parent_ids,
    ) = remove_cross_split_duplicates(
        train_questions,
        train_labels,
        train_parent_ids,
        validation_questions,
        validation_labels,
        validation_parent_ids,
        test_questions,
        test_labels,
        test_parent_ids,
    )

    print(
        f"Validation duplicates removed: "
        f"{original_validation_count - len(validation_questions)}"
    )

    print(
        f"Test duplicates removed: "
        f"{original_test_count - len(test_questions)}"
    )

    print()
    print(
        f"Final training examples   : {len(train_questions):,}"
    )

    print(
        f"Final validation examples : {len(validation_questions):,}"
    )

    print(
        f"Final test examples       : {len(test_questions):,}"
    )

    # ------------------------------------------------------------------------
    # Distributions
    # ------------------------------------------------------------------------

    def print_distribution(name, labels):

        counts = Counter(labels)

        print()
        print(name)

        for label in ["1-hop", "2-hop", "3-hop", "4-hop"]:

            count = counts[label]

            percentage = (
                count / len(labels) * 100
                if labels
                else 0
            )

            print(
                f"{label:<10} "
                f"{count:>6,} "
                f"({percentage:6.2f}%)"
            )

    print_distribution(
        "TRAIN DISTRIBUTION",
        train_labels,
    )

    print_distribution(
        "VALIDATION DISTRIBUTION",
        validation_labels,
    )

    print_distribution(
        "TEST DISTRIBUTION",
        test_labels,
    )

    # ------------------------------------------------------------------------
    # Features
    # ------------------------------------------------------------------------

    (
        X_train,
        X_validation,
        X_test,
        word_vectorizer,
        char_vectorizer,
    ) = build_tfidf_features(
        train_questions,
        validation_questions,
        test_questions,
    )

    # ------------------------------------------------------------------------
    # Models
    # ------------------------------------------------------------------------

    models = {}

    for class_weight in [None, "balanced"]:

        weight_name = (
            "unbalanced"
            if class_weight is None
            else "balanced"
        )

        models[
            f"logistic_regression_{weight_name}"
        ] = LogisticRegression(
            C=2.0,
            max_iter=2000,
            solver="lbfgs",
            class_weight=class_weight,
            random_state=RANDOM_STATE,
        )

        models[
            f"linear_svm_{weight_name}"
        ] = LinearSVC(
            C=1.0,
            class_weight=class_weight,
            max_iter=5000,
            random_state=RANDOM_STATE,
        )

    # ComplementNB cannot use negative/standardized dense features.
    # It can still operate on the TF-IDF sparse representation.
    #
    # We therefore evaluate it separately on the TF-IDF portion.
    tfidf_dimension = (
        X_train.shape[1]
        - 20
    )

    X_train_tfidf = X_train[:, :tfidf_dimension]
    X_validation_tfidf = X_validation[:, :tfidf_dimension]
    X_test_tfidf = X_test[:, :tfidf_dimension]

    models[
        "complement_naive_bayes"
    ] = ComplementNB(
        alpha=0.1
    )

    # ------------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------------

    results = {}

    print()
    print("=" * 76)
    print("VALIDATION MODEL COMPARISON")
    print("=" * 76)

    for name, model in models.items():

        print()
        print(
            f"TRAINING: {name}"
        )

        if name == "complement_naive_bayes":

            model.fit(
                X_train_tfidf,
                train_labels,
            )

            result = evaluate_model(
                model,
                X_validation_tfidf,
                validation_labels,
                name,
            )

        else:

            model.fit(
                X_train,
                train_labels,
            )

            result = evaluate_model(
                model,
                X_validation,
                validation_labels,
                name,
            )

        results[name] = result

    # ------------------------------------------------------------------------
    # Model comparison
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("MODEL COMPARISON")
    print("=" * 76)

    print()
    print(
        f"{'Model':<35}"
        f"{'Accuracy':>10}"
        f"{'Macro F1':>12}"
    )

    print("-" * 60)

    for name, result in results.items():

        print(
            f"{name:<35}"
            f"{result['accuracy']:>10.4f}"
            f"{result['macro_f1']:>12.4f}"
        )

    best_name = max(
        results,
        key=lambda name: results[name]["macro_f1"],
    )

    best_validation_f1 = results[
        best_name
    ]["macro_f1"]

    print()
    print(
        f"BEST VALIDATION MODEL: {best_name}"
    )

    print(
        f"BEST VALIDATION MACRO F1: "
        f"{best_validation_f1:.4f}"
    )

    # ------------------------------------------------------------------------
    # Final test
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("FINAL TEST EVALUATION")
    print("=" * 76)

    best_model = models[best_name]

    if best_name == "complement_naive_bayes":

        test_result = evaluate_model(
            best_model,
            X_test_tfidf,
            test_labels,
            best_name,
        )

    else:

        test_result = evaluate_model(
            best_model,
            X_test,
            test_labels,
            best_name,
        )

    # ------------------------------------------------------------------------
    # Confusion matrix
    # ------------------------------------------------------------------------

    EVALUATION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    labels_order = [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]

    cm = confusion_matrix(
        test_labels,
        test_result["predictions"],
        labels=labels_order,
    )

    plt.figure(
        figsize=(8, 7)
    )

    plt.imshow(
        cm,
        interpolation="nearest",
    )

    plt.title(
        "MuSiQue Hop Classifier V2 — Test Confusion Matrix"
    )

    plt.colorbar()

    plt.xticks(
        range(len(labels_order)),
        labels_order,
    )

    plt.yticks(
        range(len(labels_order)),
        labels_order,
    )

    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(len(labels_order)):
        for j in range(len(labels_order)):

            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
            )

    plt.tight_layout()

    confusion_path = (
        EVALUATION_DIR
        / "confusion_matrix_test.png"
    )

    plt.savefig(
        confusion_path,
        dpi=200,
    )

    plt.close()

    print()
    print(
        f"Confusion matrix saved to:\n"
        f"{confusion_path}"
    )

    # ------------------------------------------------------------------------
    # Save metrics
    # ------------------------------------------------------------------------

    metrics = {
        "model": best_name,
        "validation": {
            "accuracy": best_validation_f1
            * 0
            + results[best_name]["accuracy"],
            "macro_f1": results[best_name]["macro_f1"],
            "precision": results[best_name]["precision"],
            "recall": results[best_name]["recall"],
            "weighted_f1": results[best_name]["weighted_f1"],
        },
        "test": {
            "accuracy": test_result["accuracy"],
            "macro_f1": test_result["macro_f1"],
            "precision": test_result["precision"],
            "recall": test_result["recall"],
            "weighted_f1": test_result["weighted_f1"],
        },
        "dataset": {
            "train": len(train_questions),
            "validation": len(validation_questions),
            "test": len(test_questions),
        },
        "feature_count": X_train.shape[1],
    }

    metrics_path = (
        EVALUATION_DIR
        / "metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            metrics,
            f,
            indent=2,
        )

    # ------------------------------------------------------------------------
    # Save production model
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("SAVING PRODUCTION PIPELINE")
    print("=" * 76)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    production_pipeline = {
        "model": best_model,
        "word_vectorizer": word_vectorizer,
        "char_vectorizer": char_vectorizer,
        "labels": labels_order,
        "model_name": best_name,
        "random_state": RANDOM_STATE,
        "structural_feature_count": 20,
    }

    model_path = (
        MODEL_DIR
        / "query_hop_classifier_v2.pkl"
    )

    joblib.dump(
        production_pipeline,
        model_path,
        compress=3,
    )

    print()
    print(
        f"Production model saved to:\n"
        f"{model_path}"
    )

    print()
    print(
        f"Metrics saved to:\n"
        f"{metrics_path}"
    )

    # ------------------------------------------------------------------------
    # Sample predictions
    # ------------------------------------------------------------------------

    print()
    print("=" * 76)
    print("SAMPLE PREDICTIONS")
    print("=" * 76)

    samples = [
        "Who was the president of the United States?",
        "Who was the president of the United States in 1999?",
        "Who was the president of the United States in 1999 and where was he born?",
        "What is the capital of the country where the Eiffel Tower is located?",
        "Who wrote the song that was performed by the singer who won the award?",
        "What year did the writer of Crazy Little Thing Called Love die?",
    ]

    sample_word = word_vectorizer.transform(samples)
    sample_char = char_vectorizer.transform(samples)

    sample_struct = csr_matrix(
        extract_structural_features(samples)
    )

    sample_X = hstack(
        [
            sample_word,
            sample_char,
            sample_struct,
        ],
        format="csr",
    )

    if best_name == "complement_naive_bayes":

        sample_X_tfidf = sample_X[:, :tfidf_dimension]

        sample_predictions = best_model.predict(
            sample_X_tfidf
        )

    else:

        sample_predictions = best_model.predict(
            sample_X
        )

    for question, prediction in zip(
        samples,
        sample_predictions,
    ):

        print()
        print(f"Question: {question}")
        print(f"Prediction: {prediction}")

    print()
    print("=" * 76)
    print("V2 CLASSICAL ML TRAINING COMPLETE")
    print("=" * 76)

    print()
    print(
        f"Best model: {best_name}"
    )

    print(
        f"Validation Macro F1: "
        f"{best_validation_f1:.4f}"
    )

    print(
        f"Test Macro F1: "
        f"{test_result['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
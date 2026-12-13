from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import numpy as np


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

BASE = (
    ROOT
    / "ml"
    / "data"
    / "processed"
    / "musique_hop_classifier"
)


# ============================================================
# LOAD
# ============================================================

def load_jsonl(path):

    records = []

    with path.open(
        "r",
        encoding="utf-8"
    ) as f:

        for line in f:

            records.append(
                json.loads(line)
            )

    return records


# ============================================================
# TEXT FEATURES
# ============================================================

def extract_features(text):

    words = text.split()

    lower = text.lower()

    return {
        "characters": len(text),
        "words": len(words),
        "question_marks": text.count("?"),
        "commas": text.count(","),
        "and": len(
            re.findall(
                r"\band\b",
                lower
            )
        ),
        "or": len(
            re.findall(
                r"\bor\b",
                lower
            )
        ),
        "where": len(
            re.findall(
                r"\bwhere\b",
                lower
            )
        ),
        "who": len(
            re.findall(
                r"\bwho\b",
                lower
            )
        ),
        "what": len(
            re.findall(
                r"\bwhat\b",
                lower
            )
        ),
        "which": len(
            re.findall(
                r"\bwhich\b",
                lower
            )
        ),
        "when": len(
            re.findall(
                r"\bwhen\b",
                lower
            )
        ),
        "that": len(
            re.findall(
                r"\bthat\b",
                lower
            )
        ),
        "where_clauses": len(
            re.findall(
                r"\bwhere\b|\bwho\b|\bthat\b|\bwhich\b",
                lower
            )
        ),
    }


# ============================================================
# DATASET SUMMARY
# ============================================================

def analyze_dataset(
    name,
    records
):

    print()
    print("=" * 80)
    print(name)
    print("=" * 80)

    print(
        f"Examples: {len(records):,}"
    )

    distribution = Counter(
        record["label"]
        for record in records
    )

    print(
        "\nClass distribution:"
    )

    for label in [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]:

        count = distribution[label]

        percentage = (
            count / len(records) * 100
        )

        print(
            f"{label:8s} "
            f"{count:6,} "
            f"({percentage:6.2f}%)"
        )

    # --------------------------------------------------------
    # Feature statistics
    # --------------------------------------------------------

    feature_names = [
        "characters",
        "words",
        "question_marks",
        "commas",
        "and",
        "or",
        "where",
        "who",
        "what",
        "which",
        "when",
        "that",
        "where_clauses",
    ]

    print(
        "\nFeature statistics by hop:"
    )

    for hop in [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]:

        hop_records = [
            r
            for r in records
            if r["label"] == hop
        ]

        if not hop_records:
            continue

        feature_values = [
            extract_features(
                r["question"]
            )
            for r in hop_records
        ]

        print()
        print(
            f"{hop} "
            f"(n={len(hop_records):,})"
        )

        for feature in feature_names:

            values = np.array([
                item[feature]
                for item in feature_values
            ])

            print(
                f"  {feature:18s} "
                f"mean={values.mean():7.2f} "
                f"median={np.median(values):7.2f} "
                f"p90={np.percentile(values, 90):7.2f}"
            )


# ============================================================
# DUPLICATE ANALYSIS
# ============================================================

def analyze_duplicates(
    name,
    records
):

    print()
    print("=" * 80)
    print(
        f"{name} DUPLICATE ANALYSIS"
    )
    print("=" * 80)

    questions = [
        r["question"].strip().lower()
        for r in records
    ]

    counts = Counter(
        questions
    )

    duplicates = {
        q: count
        for q, count in counts.items()
        if count > 1
    }

    print(
        f"Unique questions: "
        f"{len(counts):,}"
    )

    print(
        f"Duplicate question groups: "
        f"{len(duplicates):,}"
    )

    print(
        f"Examples belonging to "
        f"duplicate groups: "
        f"{sum(duplicates.values()):,}"
    )

    # Check contradictory labels

    question_labels = {}

    for record in records:

        q = record[
            "question"
        ].strip().lower()

        label = record[
            "label"
        ]

        question_labels.setdefault(
            q,
            set()
        ).add(label)

    conflicts = {
        q: labels
        for q, labels
        in question_labels.items()
        if len(labels) > 1
    }

    print(
        f"Questions with conflicting "
        f"labels: {len(conflicts):,}"
    )

    if conflicts:

        print(
            "\nExamples of conflicting labels:"
        )

        for q, labels in list(
            conflicts.items()
        )[:10]:

            print(
                f"  {labels} -> {q}"
            )


# ============================================================
# TRAIN / VALIDATION / TEST QUESTION OVERLAP
# ============================================================

def analyze_cross_split_overlap(
    train,
    validation,
    test
):

    print()
    print("=" * 80)
    print(
        "CROSS-SPLIT QUESTION OVERLAP"
    )
    print("=" * 80)

    sets = {}

    for name, records in [
        ("train", train),
        ("validation", validation),
        ("test", test),
    ]:

        sets[name] = {
            r["question"]
            .strip()
            .lower()
            for r in records
        }

    for a, b in [
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ]:

        overlap = (
            sets[a]
            & sets[b]
        )

        print(
            f"{a:12s} ∩ {b:12s}: "
            f"{len(overlap):,}"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)

    print(
        "PreQRAG — MuSiQue Dataset Diagnostic"
    )

    print("=" * 80)

    train = load_jsonl(
        BASE / "train.jsonl"
    )

    validation = load_jsonl(
        BASE / "validation.jsonl"
    )

    test = load_jsonl(
        BASE / "test.jsonl"
    )

    print(
        f"\nLoaded:"
    )

    print(
        f"Train      : {len(train):,}"
    )

    print(
        f"Validation : {len(validation):,}"
    )

    print(
        f"Test       : {len(test):,}"
    )

    analyze_dataset(
        "TRAIN",
        train
    )

    analyze_dataset(
        "VALIDATION",
        validation
    )

    analyze_dataset(
        "TEST",
        test
    )

    analyze_duplicates(
        "TRAIN",
        train
    )

    analyze_duplicates(
        "VALIDATION",
        validation
    )

    analyze_duplicates(
        "TEST",
        test
    )

    analyze_cross_split_overlap(
        train,
        validation,
        test
    )

    print()
    print("=" * 80)
    print(
        "DATASET DIAGNOSTIC COMPLETE"
    )
    print("=" * 80)


if __name__ == "__main__":

    main()
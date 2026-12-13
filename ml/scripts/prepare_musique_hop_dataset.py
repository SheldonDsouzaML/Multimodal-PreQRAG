from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from sklearn.model_selection import train_test_split


# ============================================================
# PATHS
# ============================================================

ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = ROOT / "ml" / "data" / "raw" / "musique"

TRAIN_FILE = RAW_DIR / "musique_full_v1.0_train.jsonl"
DEV_FILE = RAW_DIR / "musique_full_v1.0_dev.jsonl"

OUTPUT_DIR = (
    ROOT
    / "ml"
    / "data"
    / "processed"
    / "musique_hop_classifier"
)


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

VALIDATION_SIZE = 0.20

# We do NOT force 4-hop to 8,000.
# We preserve every genuine 4-hop training example.
MAX_PER_CLASS = {
    "1-hop": 8000,
    "2-hop": 8000,
    "3-hop": 8000,
    "4-hop": 8000,
}


# ============================================================
# JSONL
# ============================================================

def read_jsonl(path: Path) -> list[dict]:

    records = []

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(
            file,
            start=1
        ):

            line = line.strip()

            if not line:
                continue

            try:

                record = json.loads(line)

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON in {path} "
                    f"at line {line_number}"
                ) from exc

            records.append(record)

    return records


def write_jsonl(
    path: Path,
    records: list[dict]
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with path.open(
        "w",
        encoding="utf-8"
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False
                )
                + "\n"
            )


# ============================================================
# TEXT NORMALIZATION
# ============================================================

def normalize_question(
    question: str
) -> str:

    return " ".join(
        question.strip().split()
    )


# ============================================================
# CONVERT ONE PARENT RECORD
# ============================================================

def convert_parent(
    record: dict
) -> list[dict]:

    parent_id = record["id"]

    question = normalize_question(
        record.get(
            "question",
            ""
        )
    )

    decomposition = record.get(
        "question_decomposition",
        []
    )

    hop_count = len(
        decomposition
    )

    examples = []

    # --------------------------------------------------------
    # Original multi-hop question
    # --------------------------------------------------------

    if (
        question
        and hop_count in {2, 3, 4}
    ):

        examples.append(
            {
                "id": parent_id,
                "parent_id": parent_id,
                "question": question,
                "hop": hop_count,
                "label": f"{hop_count}-hop",
                "source": "musique_original",
            }
        )

    # --------------------------------------------------------
    # Individual decomposition questions
    #
    # Each decomposition step is itself a single-hop
    # reasoning operation.
    # --------------------------------------------------------

    for step_index, step in enumerate(
        decomposition
    ):

        step_question = normalize_question(
            step.get(
                "question",
                ""
            )
        )

        if not step_question:
            continue

        examples.append(
            {
                "id": (
                    f"{parent_id}"
                    f"__step_{step_index + 1}"
                ),
                "parent_id": parent_id,
                "question": step_question,
                "hop": 1,
                "label": "1-hop",
                "source": "musique_decomposition",
            }
        )

    return examples


# ============================================================
# BUILD PARENT GROUPS
# ============================================================

def build_parent_groups(
    records: list[dict]
) -> dict[str, list[dict]]:

    groups = {}

    for record in records:

        parent_id = record["id"]

        examples = convert_parent(
            record
        )

        if examples:

            groups[parent_id] = examples

    return groups


# ============================================================
# GLOBAL QUESTION DEDUPLICATION
# ============================================================

def remove_duplicate_questions(
    groups: dict[str, list[dict]]
) -> dict[str, list[dict]]:

    """
    Remove duplicate questions BEFORE splitting.

    This is important because otherwise the exact same
    question could appear in both train and validation.

    If a question occurs more than once across parent
    records, the first occurrence is retained.
    """

    seen_questions = set()

    cleaned_groups = {}

    duplicate_count = 0

    for parent_id, examples in groups.items():

        cleaned_examples = []

        for example in examples:

            key = example[
                "question"
            ].lower()

            if key in seen_questions:

                duplicate_count += 1

                continue

            seen_questions.add(key)

            cleaned_examples.append(
                example
            )

        if cleaned_examples:

            cleaned_groups[
                parent_id
            ] = cleaned_examples

    print(
        f"Global duplicate questions removed: "
        f"{duplicate_count:,}"
    )

    return cleaned_groups


# ============================================================
# GROUPED TRAIN / VALIDATION SPLIT
# ============================================================

def split_parent_groups(
    groups: dict[str, list[dict]]
) -> tuple[
    list[str],
    list[str]
]:

    parent_ids = list(
        groups.keys()
    )

    # Determine the original reasoning depth
    # of each parent.
    #
    # This lets us stratify the split so that
    # 2/3/4-hop questions remain represented
    # in both train and validation.

    parent_hops = []

    valid_parent_ids = []

    for parent_id in parent_ids:

        examples = groups[
            parent_id
        ]

        multihop_examples = [
            example
            for example in examples
            if example["hop"] in {2, 3, 4}
        ]

        if not multihop_examples:
            continue

        hop = multihop_examples[0][
            "hop"
        ]

        valid_parent_ids.append(
            parent_id
        )

        parent_hops.append(
            hop
        )

    train_ids, validation_ids = (
        train_test_split(
            valid_parent_ids,
            test_size=VALIDATION_SIZE,
            random_state=SEED,
            stratify=parent_hops,
        )
    )

    return (
        train_ids,
        validation_ids
    )


# ============================================================
# FLATTEN GROUPS
# ============================================================

def flatten_groups(
    groups: dict[str, list[dict]],
    parent_ids: list[str]
) -> list[dict]:

    examples = []

    for parent_id in parent_ids:

        examples.extend(
            groups[parent_id]
        )

    return examples


# ============================================================
# BALANCE TRAINING SET
# ============================================================

def balance_training(
    examples: list[dict]
) -> list[dict]:

    rng = random.Random(
        SEED
    )

    grouped = defaultdict(list)

    for example in examples:

        grouped[
            example["label"]
        ].append(example)

    result = []

    print()
    print("=" * 70)
    print("TRAINING BALANCE")
    print("=" * 70)

    for label in [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]:

        items = grouped[label]

        original_count = len(
            items
        )

        limit = MAX_PER_CLASS[
            label
        ]

        if original_count > limit:

            items = rng.sample(
                items,
                limit
            )

        print(
            f"{label:<8} "
            f"{original_count:>8,} "
            f"-> "
            f"{len(items):>8,}"
        )

        result.extend(
            items
        )

    rng.shuffle(
        result
    )

    return result


# ============================================================
# DISTRIBUTION
# ============================================================

def print_distribution(
    name: str,
    examples: list[dict]
) -> None:

    counts = Counter(
        example["label"]
        for example in examples
    )

    print()
    print("=" * 70)
    print(
        f"{name.upper()} DISTRIBUTION"
    )
    print("=" * 70)

    print(
        f"Total examples: "
        f"{len(examples):,}"
    )

    for label in [
        "1-hop",
        "2-hop",
        "3-hop",
        "4-hop",
    ]:

        count = counts[label]

        percentage = (
            100 * count / len(examples)
            if examples
            else 0
        )

        print(
            f"{label:<8} "
            f"{count:>8,} "
            f"({percentage:>6.2f}%)"
        )


# ============================================================
# PARENT DISTRIBUTION
# ============================================================

def print_parent_distribution(
    name: str,
    groups: dict[str, list[dict]],
    parent_ids: list[str]
) -> None:

    counts = Counter()

    for parent_id in parent_ids:

        for example in groups[
            parent_id
        ]:

            if example["hop"] in {
                2,
                3,
                4
            }:

                counts[
                    example["label"]
                ] += 1

    print()
    print(
        f"{name} parent-question distribution:"
    )

    for label in [
        "2-hop",
        "3-hop",
        "4-hop",
    ]:

        print(
            f"  {label}: "
            f"{counts[label]:,}"
        )


# ============================================================
# LEAKAGE CHECK
# ============================================================

def check_parent_leakage(
    train_examples: list[dict],
    validation_examples: list[dict]
) -> None:

    train_parents = {
        example["parent_id"]
        for example in train_examples
    }

    validation_parents = {
        example["parent_id"]
        for example in validation_examples
    }

    overlap = (
        train_parents
        &
        validation_parents
    )

    print()
    print("=" * 70)
    print("PARENT LEAKAGE CHECK")
    print("=" * 70)

    print(
        f"Train parent IDs: "
        f"{len(train_parents):,}"
    )

    print(
        f"Validation parent IDs: "
        f"{len(validation_parents):,}"
    )

    print(
        f"Overlapping parent IDs: "
        f"{len(overlap):,}"
    )

    if overlap:

        raise RuntimeError(
            "DATA LEAKAGE DETECTED: "
            "parent IDs occur in both train "
            "and validation."
        )

    print(
        "PASS — No parent-level leakage."
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print(
        "PreQRAG — Leakage-Safe MuSiQue Hop Dataset"
    )
    print("=" * 70)

    print()
    print(
        "Classes:"
    )

    print(
        "1-hop = individual MuSiQue decomposition step"
    )

    print(
        "2-hop = original MuSiQue 2-hop question"
    )

    print(
        "3-hop = original MuSiQue 3-hop question"
    )

    print(
        "4-hop = original MuSiQue 4-hop question"
    )

    # --------------------------------------------------------
    # Load files
    # --------------------------------------------------------

    print()
    print(
        "Loading MuSiQue..."
    )

    train_records = read_jsonl(
        TRAIN_FILE
    )

    dev_records = read_jsonl(
        DEV_FILE
    )

    print(
        f"MuSiQue TRAIN records: "
        f"{len(train_records):,}"
    )

    print(
        f"MuSiQue DEV records:   "
        f"{len(dev_records):,}"
    )

    # --------------------------------------------------------
    # Build training parent groups
    # --------------------------------------------------------

    print()
    print(
        "Building training parent groups..."
    )

    train_groups = build_parent_groups(
        train_records
    )

    print(
        f"Training parent groups: "
        f"{len(train_groups):,}"
    )

    train_groups = (
        remove_duplicate_questions(
            train_groups
        )
    )

    # --------------------------------------------------------
    # Grouped train / validation split
    # --------------------------------------------------------

    print()
    print(
        "Creating grouped train/validation split..."
    )

    (
        train_parent_ids,
        validation_parent_ids
    ) = split_parent_groups(
        train_groups
    )

    print(
        f"Training parents: "
        f"{len(train_parent_ids):,}"
    )

    print(
        f"Validation parents: "
        f"{len(validation_parent_ids):,}"
    )

    # --------------------------------------------------------
    # Flatten
    # --------------------------------------------------------

    train_examples = flatten_groups(
        train_groups,
        train_parent_ids
    )

    validation_examples = flatten_groups(
        train_groups,
        validation_parent_ids
    )

    # --------------------------------------------------------
    # Balance TRAIN ONLY
    # --------------------------------------------------------

    train_examples = balance_training(
        train_examples
    )

    random.Random(
        SEED
    ).shuffle(
        validation_examples
    )

    # --------------------------------------------------------
    # Final test = MuSiQue DEV
    #
    # IMPORTANT:
    # We never use this during model training,
    # tuning, or validation.
    # --------------------------------------------------------

    print()
    print(
        "Building FINAL TEST set from MuSiQue DEV..."
    )

    test_groups = build_parent_groups(
        dev_records
    )

    test_groups = (
        remove_duplicate_questions(
            test_groups
        )
    )

    test_parent_ids = list(
        test_groups.keys()
    )

    test_examples = flatten_groups(
        test_groups,
        test_parent_ids
    )

    random.Random(
        SEED
    ).shuffle(
        test_examples
    )

    # --------------------------------------------------------
    # Distribution reports
    # --------------------------------------------------------

    print_distribution(
        "TRAIN",
        train_examples
    )

    print_distribution(
        "VALIDATION",
        validation_examples
    )

    print_distribution(
        "FINAL TEST",
        test_examples
    )

    # --------------------------------------------------------
    # Parent distribution
    # --------------------------------------------------------

    print_parent_distribution(
        "TRAIN",
        train_groups,
        train_parent_ids
    )

    print_parent_distribution(
        "VALIDATION",
        train_groups,
        validation_parent_ids
    )

    print_parent_distribution(
        "FINAL TEST",
        test_groups,
        test_parent_ids
    )

    # --------------------------------------------------------
    # Leakage check
    # --------------------------------------------------------

    check_parent_leakage(
        train_examples,
        validation_examples
    )

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_output = (
        OUTPUT_DIR / "train.jsonl"
    )

    validation_output = (
        OUTPUT_DIR / "validation.jsonl"
    )

    test_output = (
        OUTPUT_DIR / "test.jsonl"
    )

    write_jsonl(
        train_output,
        train_examples
    )

    write_jsonl(
        validation_output,
        validation_examples
    )

    write_jsonl(
        test_output,
        test_examples
    )

    # --------------------------------------------------------
    # Final
    # --------------------------------------------------------

    print()
    print("=" * 70)
    print(
        "DATASET PREPARATION COMPLETE"
    )
    print("=" * 70)

    print()
    print(
        "Output directory:"
    )

    print(
        OUTPUT_DIR
    )

    print()
    print(
        f"Train:      "
        f"{len(train_examples):,}"
    )

    print(
        f"Validation: "
        f"{len(validation_examples):,}"
    )

    print(
        f"Test:       "
        f"{len(test_examples):,}"
    )

    print()
    print(
        "Files:"
    )

    print(
        train_output
    )

    print(
        validation_output
    )

    print(
        test_output
    )


if __name__ == "__main__":
    main()
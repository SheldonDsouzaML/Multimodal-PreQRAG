"""
PreQRAG — Production Query Dataset Preparation

Purpose
-------
Build two leakage-safe classical ML datasets:

1. Complexity classifier
   simple vs multi-hop

2. Hop estimator
   2-hop vs 3-hop vs 4-hop

Design principles
-----------------
- Classical ML only
- No neural networks
- No transformers
- No embeddings
- No SMOTE
- No synthetic examples
- No MuSiQue test-set usage
- Parent-level leakage prevention
- Global duplicate removal
- Deterministic random seed
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


# ============================================================================
# CONFIGURATION
# ============================================================================

SEED = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_MUSIQUE_DIR = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "raw"
    / "musique"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "ml"
    / "data"
    / "processed"
    / "production_query_dataset"
)

SINGLE_HOP_FILE = (
    RAW_MUSIQUE_DIR
    / "dev_test_singlehop_questions_v1.0.json"
)

MUSIQUE_TRAIN_FILE = (
    RAW_MUSIQUE_DIR
    / "musique_full_v1.0_train.jsonl"
)

MUSIQUE_DEV_FILE = (
    RAW_MUSIQUE_DIR
    / "musique_full_v1.0_dev.jsonl"
)

VALIDATION_RATIO = 0.20


# ============================================================================
# GENERAL UTILITIES
# ============================================================================

def set_seed() -> None:
    random.seed(SEED)


def ensure_directories() -> None:

    paths = [
        OUTPUT_DIR / "complexity",
        OUTPUT_DIR / "hop",
    ]

    for path in paths:
        path.mkdir(
            parents=True,
            exist_ok=True,
        )


def normalize_question(question: str) -> str:

    if question is None:
        return ""

    question = str(question)

    # Normalize whitespace.
    question = re.sub(
        r"\s+",
        " ",
        question.strip(),
    )

    return question.casefold()


def read_jsonl(path: Path) -> List[dict]:

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as f:

        for line_number, line in enumerate(
            f,
            start=1,
        ):

            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:

                raise ValueError(
                    f"Invalid JSON at "
                    f"{path}:{line_number}"
                ) from exc

            records.append(record)

    return records


def write_jsonl(
    records: Iterable[dict],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:

        for record in records:

            f.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


# ============================================================================
# MUSIQUE UTILITIES
# ============================================================================

def get_musique_hop(record: dict) -> int | None:
    """
    Determine the number of reasoning hops.

    MuSiQue IDs normally look like:

        2hop__...
        3hop1__...
        3hop2__...
        4hop1__...
        4hop2__...

    We primarily use question_decomposition because it is the
    semantic ground truth contained in the dataset.
    """

    decomposition = record.get(
        "question_decomposition"
    )

    if isinstance(
        decomposition,
        list,
    ) and decomposition:

        return len(decomposition)

    record_id = str(
        record.get(
            "id",
            "",
        )
    ).lower()

    match = re.match(
        r"([234])hop",
        record_id,
    )

    if match:
        return int(
            match.group(1)
        )

    return None


def get_parent_id(record: dict) -> str:

    """
    MuSiQue records contain a parent-level question identity.

    For the full MuSiQue dataset, the ID itself identifies the
    underlying multi-hop question.

    We intentionally do not split answerable/unanswerable variants
    across train/validation.
    """

    if record.get("parent_id"):
        return str(
            record["parent_id"]
        )

    return str(
        record.get(
            "id",
            "",
        )
    )


def get_question(record: dict) -> str:

    question = record.get(
        "question",
        "",
    )

    if not isinstance(
        question,
        str,
    ):
        question = str(question)

    return question.strip()


# ============================================================================
# SINGLE-HOP DATASET
# ============================================================================

def load_single_hop_questions() -> List[dict]:

    print("=" * 80)
    print("LOADING NATURAL SINGLE-HOP QUESTIONS")
    print("=" * 80)

    print(
        f"File: {SINGLE_HOP_FILE}"
    )

    if not SINGLE_HOP_FILE.exists():

        raise FileNotFoundError(
            f"Single-hop dataset not found:\n"
            f"{SINGLE_HOP_FILE}"
        )

    with SINGLE_HOP_FILE.open(
        "r",
        encoding="utf-8",
    ) as f:

        data = json.load(f)

    if not isinstance(
        data,
        dict,
    ):
        raise ValueError(
            "Expected single-hop JSON "
            "to contain a dictionary."
        )

    records = []

    source_counts = Counter()

    for source, questions in data.items():

        if not isinstance(
            questions,
            list,
        ):
            continue

        for item in questions:

            if not isinstance(
                item,
                dict,
            ):
                continue

            question = get_question(
                item
            )

            if not question:
                continue

            record = {
                "id": str(
                    item.get(
                        "id",
                        "",
                    )
                ),
                "question": question,
                "label": "simple",
                "complexity": "simple",
                "source": source,
                "parent_id": str(
                    item.get(
                        "id",
                        "",
                    )
                ),
            }

            records.append(
                record
            )

            source_counts[
                source
            ] += 1

    print()
    print("Source distribution:")

    for source in sorted(
        source_counts
    ):

        print(
            f"  {source:<20}"
            f"{source_counts[source]:>8,}"
        )

    print()
    print(
        f"Total single-hop questions: "
        f"{len(records):,}"
    )

    return records


# ============================================================================
# MUSIQUE RECORD LOADING
# ============================================================================

def load_musique() -> Tuple[
    List[dict],
    List[dict],
]:

    print("=" * 80)
    print("LOADING MUSIQUE")
    print("=" * 80)

    if not MUSIQUE_TRAIN_FILE.exists():

        raise FileNotFoundError(
            f"MuSiQue train file not found:\n"
            f"{MUSIQUE_TRAIN_FILE}"
        )

    if not MUSIQUE_DEV_FILE.exists():

        raise FileNotFoundError(
            f"MuSiQue dev file not found:\n"
            f"{MUSIQUE_DEV_FILE}"
        )

    train_records = read_jsonl(
        MUSIQUE_TRAIN_FILE
    )

    dev_records = read_jsonl(
        MUSIQUE_DEV_FILE
    )

    print(
        f"MuSiQue TRAIN records: "
        f"{len(train_records):,}"
    )

    print(
        f"MuSiQue DEV records:   "
        f"{len(dev_records):,}"
    )

    return (
        train_records,
        dev_records,
    )


# ============================================================================
# QUESTION DEDUPLICATION
# ============================================================================

def deduplicate_questions(
    records: List[dict],
) -> Tuple[List[dict], int]:
    """
    Keep the first occurrence of each normalized question.

    This is intentionally deterministic.

    We do NOT synthesize data to fix class imbalance.
    """

    seen = set()

    output = []

    duplicates = 0

    for record in records:

        question = get_question(
            record
        )

        normalized = normalize_question(
            question
        )

        if not normalized:
            continue

        if normalized in seen:

            duplicates += 1
            continue

        seen.add(
            normalized
        )

        output.append(
            record
        )

    return (
        output,
        duplicates,
    )


# ============================================================================
# PARENT GROUPING
# ============================================================================

def group_by_parent(
    records: List[dict],
) -> Dict[str, List[dict]]:

    groups = defaultdict(list)

    for record in records:

        parent_id = get_parent_id(
            record
        )

        groups[parent_id].append(
            record
        )

    return dict(groups)


# ============================================================================
# PARENT-LEVEL TRAIN/VALIDATION SPLIT
# ============================================================================

def split_musique_by_parent(
    records: List[dict],
    validation_ratio: float,
    seed: int,
) -> Tuple[
    List[dict],
    List[dict],
]:

    groups = group_by_parent(
        records
    )

    parent_ids = list(
        groups.keys()
    )

    rng = random.Random(
        seed
    )

    rng.shuffle(
        parent_ids
    )

    validation_count = int(
        round(
            len(parent_ids)
            * validation_ratio
        )
    )

    validation_parent_ids = set(
        parent_ids[
            :validation_count
        ]
    )

    train_records = []
    validation_records = []

    for parent_id in parent_ids:

        if parent_id in validation_parent_ids:

            validation_records.extend(
                groups[parent_id]
            )

        else:

            train_records.extend(
                groups[parent_id]
            )

    return (
        train_records,
        validation_records,
    )


# ============================================================================
# PARENT LEAKAGE CHECK
# ============================================================================

def check_parent_leakage(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> Dict[str, int]:

    train_ids = {
        get_parent_id(r)
        for r in train
    }

    validation_ids = {
        get_parent_id(r)
        for r in validation
    }

    test_ids = {
        get_parent_id(r)
        for r in test
    }

    overlaps = {

        "train_validation":
            len(
                train_ids
                & validation_ids
            ),

        "train_test":
            len(
                train_ids
                & test_ids
            ),

        "validation_test":
            len(
                validation_ids
                & test_ids
            ),
    }

    return overlaps


def print_parent_leakage(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> None:

    overlaps = check_parent_leakage(
        train,
        validation,
        test,
    )

    print()
    print(
        "Parent leakage check:"
    )

    print(
        f"  train ∩ validation: "
        f"{overlaps['train_validation']}"
    )

    print(
        f"  train ∩ test:       "
        f"{overlaps['train_test']}"
    )

    print(
        f"  validation ∩ test:   "
        f"{overlaps['validation_test']}"
    )

    if any(
        value != 0
        for value in overlaps.values()
    ):

        raise RuntimeError(
            "PARENT LEAKAGE DETECTED."
        )

    print(
        "  PASS — No parent-level leakage."
    )


# ============================================================================
# QUESTION OVERLAP CHECK
# ============================================================================

def question_set(
    records: List[dict],
) -> set:

    return {
        normalize_question(
            get_question(record)
        )
        for record in records
        if get_question(record)
    }


def check_question_overlap(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> Dict[str, int]:

    train_questions = question_set(
        train
    )

    validation_questions = question_set(
        validation
    )

    test_questions = question_set(
        test
    )

    return {

        "train_validation":
            len(
                train_questions
                & validation_questions
            ),

        "train_test":
            len(
                train_questions
                & test_questions
            ),

        "validation_test":
            len(
                validation_questions
                & test_questions
            ),
    }


def remove_cross_split_question_overlap(
    train: List[dict],
    validation: List[dict],
    test: List[dict],
) -> Tuple[
    List[dict],
    List[dict],
    List[dict],
]:

    """
    Remove duplicate questions across splits.

    Priority:

        train > validation > test

    This means a question already present in train is removed
    from validation/test.
    """

    train_questions = question_set(
        train
    )

    clean_validation = []

    for record in validation:

        q = normalize_question(
            get_question(record)
        )

        if q in train_questions:
            continue

        clean_validation.append(
            record
        )

    validation_questions = question_set(
        clean_validation
    )

    clean_test = []

    for record in test:

        q = normalize_question(
            get_question(record)
        )

        if q in train_questions:
            continue

        if q in validation_questions:
            continue

        clean_test.append(
            record
        )

    return (
        train,
        clean_validation,
        clean_test,
    )


# ============================================================================
# HOP RECORD CONVERSION
# ============================================================================

def convert_hop_record(
    record: dict,
    source: str,
) -> dict:

    hop = get_musique_hop(
        record
    )

    if hop not in {
        2,
        3,
        4,
    }:

        raise ValueError(
            "Hop dataset received "
            f"invalid hop: {hop}"
        )

    question = get_question(
        record
    )

    return {

        "id": str(
            record.get(
                "id",
                "",
            )
        ),

        "parent_id": get_parent_id(
            record
        ),

        "question": question,

        "hop": hop,

        "label": f"{hop}-hop",

        "source": source,
    }


# ============================================================================
# COMPLEXITY RECORD CONVERSION
# ============================================================================

def convert_complexity_record(
    record: dict,
    source: str,
) -> dict:

    """
    IMPORTANT:

    Complexity classification is binary.

    Every MuSiQue 2/3/4-hop question MUST receive:

        label = multi-hop

    The actual hop number is retained only as metadata.
    """

    hop = get_musique_hop(
        record
    )

    if hop not in {
        2,
        3,
        4,
    }:

        raise ValueError(
            "Complexity dataset received "
            f"invalid MuSiQue hop: {hop}"
        )

    return {

        "id": str(
            record.get(
                "id",
                "",
            )
        ),

        "parent_id": get_parent_id(
            record
        ),

        "question": get_question(
            record
        ),

        "label": "multi-hop",

        "complexity": "multi-hop",

        "hop": hop,

        "source": source,
    }


# ============================================================================
# DISTRIBUTION REPORTING
# ============================================================================

def print_distribution(
    title: str,
    records: List[dict],
    labels: List[str],
) -> None:

    print()
    print("=" * 80)
    print(title)
    print("=" * 80)

    counts = Counter(
        record.get(
            "label"
        )
        for record in records
    )

    total = len(records)

    for label in labels:

        count = counts.get(
            label,
            0,
        )

        percentage = (
            count / total * 100
            if total
            else 0
        )

        print(
            f"{label:<15}"
            f"{count:>8,}"
            f" ({percentage:>6.2f}%)"
        )

    print(
        f"{'TOTAL':<15}"
        f"{total:>8,}"
    )


# ============================================================================
# VALIDATE LABELS
# ============================================================================

def validate_labels(
    records: List[dict],
    allowed_labels: set,
    dataset_name: str,
) -> None:

    labels = {
        record.get(
            "label"
        )
        for record in records
    }

    invalid = labels - allowed_labels

    if invalid:

        raise RuntimeError(
            f"{dataset_name} contains "
            f"invalid labels: {invalid}"
        )


# ============================================================================
# HOP DATASET
# ============================================================================

def build_hop_dataset(
    musique_train: List[dict],
    musique_dev: List[dict],
) -> None:

    print("=" * 80)
    print("BUILDING HOP ESTIMATION DATASET")
    print("=" * 80)

    # ---------------------------------------------------------------
    # Only 2/3/4-hop MuSiQue records.
    # ---------------------------------------------------------------

    train_candidates = [
        convert_hop_record(
            record,
            "musique_train",
        )

        for record in musique_train

        if get_musique_hop(record)
        in {
            2,
            3,
            4,
        }
    ]

    dev_candidates = [
        convert_hop_record(
            record,
            "musique_dev",
        )

        for record in musique_dev

        if get_musique_hop(record)
        in {
            2,
            3,
            4,
        }
    ]

    print(
        f"MuSiQue train multi-hop: "
        f"{len(train_candidates):,}"
    )

    print(
        f"MuSiQue dev multi-hop:   "
        f"{len(dev_candidates):,}"
    )

    # ---------------------------------------------------------------
    # Deduplicate BEFORE parent splitting.
    # ---------------------------------------------------------------

    train_candidates, train_duplicates = (
        deduplicate_questions(
            train_candidates
        )
    )

    dev_candidates, dev_duplicates = (
        deduplicate_questions(
            dev_candidates
        )
    )

    print(
        f"Train duplicates removed: "
        f"{train_duplicates:,}"
    )

    print(
        f"Dev duplicates removed: "
        f"{dev_duplicates:,}"
    )

    # ---------------------------------------------------------------
    # Train / validation are created from MuSiQue TRAIN.
    #
    # Crucially: parent-level split.
    # ---------------------------------------------------------------

    hop_train, hop_validation = (
        split_musique_by_parent(
            train_candidates,
            VALIDATION_RATIO,
            SEED,
        )
    )

    # ---------------------------------------------------------------
    # MuSiQue DEV is untouched as final test source.
    # ---------------------------------------------------------------

    hop_test = dev_candidates

    # ---------------------------------------------------------------
    # Remove cross-split question duplicates.
    # ---------------------------------------------------------------

    (
        hop_train,
        hop_validation,
        hop_test,
    ) = remove_cross_split_question_overlap(
        hop_train,
        hop_validation,
        hop_test,
    )

    print()
    print(
        "Cross-split overlap after cleanup:"
    )

    overlap = check_question_overlap(
        hop_train,
        hop_validation,
        hop_test,
    )

    for key, value in overlap.items():

        print(
            f"  {key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Question leakage remains "
                f"in {key}."
            )

    # ---------------------------------------------------------------
    # Parent leakage.
    # ---------------------------------------------------------------

    print_parent_leakage(
        hop_train,
        hop_validation,
        hop_test,
    )

    # ---------------------------------------------------------------
    # Distribution.
    # ---------------------------------------------------------------

    labels = [
        "2-hop",
        "3-hop",
        "4-hop",
    ]

    print_distribution(
        "HOP TRAIN DISTRIBUTION",
        hop_train,
        labels,
    )

    print_distribution(
        "HOP VALIDATION DISTRIBUTION",
        hop_validation,
        labels,
    )

    print_distribution(
        "HOP FINAL TEST DISTRIBUTION",
        hop_test,
        labels,
    )

    # ---------------------------------------------------------------
    # Validate labels.
    # ---------------------------------------------------------------

    validate_labels(
        hop_train,
        set(labels),
        "Hop train",
    )

    validate_labels(
        hop_validation,
        set(labels),
        "Hop validation",
    )

    validate_labels(
        hop_test,
        set(labels),
        "Hop test",
    )

    # ---------------------------------------------------------------
    # Save.
    # ---------------------------------------------------------------

    hop_dir = (
        OUTPUT_DIR
        / "hop"
    )

    write_jsonl(
        hop_train,
        hop_dir
        / "train.jsonl",
    )

    write_jsonl(
        hop_validation,
        hop_dir
        / "validation.jsonl",
    )

    write_jsonl(
        hop_test,
        hop_dir
        / "test.jsonl",
    )

    print()
    print(
        f"Saved: {hop_dir / 'train.jsonl'}"
    )

    print(
        f"Saved: {hop_dir / 'validation.jsonl'}"
    )

    print(
        f"Saved: {hop_dir / 'test.jsonl'}"
    )


# ============================================================================
# COMPLEXITY DATASET
# ============================================================================

def build_complexity_dataset(
    single_hop: List[dict],
    musique_train: List[dict],
    musique_dev: List[dict],
) -> None:

    print("=" * 80)
    print("BUILDING COMPLEXITY CLASSIFICATION DATASET")
    print("=" * 80)

    # ========================================================================
    # SINGLE-HOP
    # ========================================================================

    simple, simple_duplicates = (
        deduplicate_questions(
            single_hop
        )
    )

    print(
        f"Simple questions after "
        f"deduplication: "
        f"{len(simple):,}"
    )

    print(
        f"Simple duplicates removed: "
        f"{simple_duplicates:,}"
    )

    # ========================================================================
    # MUSIQUE MULTI-HOP
    # ========================================================================

    multi_candidates = []

    for record in musique_train:

        hop = get_musique_hop(
            record
        )

        if hop not in {
            2,
            3,
            4,
        }:
            continue

        multi_candidates.append(
            convert_complexity_record(
                record,
                "musique_train",
            )
        )

    # MuSiQue DEV is retained separately for the final test.
    multi_dev_candidates = []

    for record in musique_dev:

        hop = get_musique_hop(
            record
        )

        if hop not in {
            2,
            3,
            4,
        }:
            continue

        multi_dev_candidates.append(
            convert_complexity_record(
                record,
                "musique_dev",
            )
        )

    # ------------------------------------------------------------------------
    # Deduplicate independently.
    # ------------------------------------------------------------------------

    multi_train_unique, train_duplicates = (
        deduplicate_questions(
            multi_candidates
        )
    )

    multi_dev_unique, dev_duplicates = (
        deduplicate_questions(
            multi_dev_candidates
        )
    )

    print(
        f"Multi-hop TRAIN questions after "
        f"deduplication: "
        f"{len(multi_train_unique):,}"
    )

    print(
        f"Multi-hop TRAIN duplicates removed: "
        f"{train_duplicates:,}"
    )

    print(
        f"Multi-hop DEV questions after "
        f"deduplication: "
        f"{len(multi_dev_unique):,}"
    )

    print(
        f"Multi-hop DEV duplicates removed: "
        f"{dev_duplicates:,}"
    )

    # ========================================================================
    # PARENT-LEVEL SPLIT OF MUSIQUE TRAIN
    # ========================================================================

    multi_train, multi_validation = (
        split_musique_by_parent(
            multi_train_unique,
            VALIDATION_RATIO,
            SEED,
        )
    )

    # MuSiQue DEV = final multi-hop test.
    multi_test = multi_dev_unique

    # ========================================================================
    # SIMPLE DATA SPLIT
    # ========================================================================

    simple = list(simple)

    rng = random.Random(
        SEED
    )

    rng.shuffle(
        simple
    )

    simple_total = len(
        simple
    )

    validation_count = int(
        round(
            simple_total
            * VALIDATION_RATIO
        )
    )

    # Use 20% validation and 20% test.
    test_count = validation_count

    simple_validation = simple[
        :validation_count
    ]

    simple_test = simple[
        validation_count:
        validation_count + test_count
    ]

    simple_train = simple[
        validation_count + test_count:
    ]

    # ========================================================================
    # COMBINE COMPLEXITY DATASET
    # ========================================================================

    complexity_train = (
        simple_train
        + multi_train
    )

    complexity_validation = (
        simple_validation
        + multi_validation
    )

    complexity_test = (
        simple_test
        + multi_test
    )

    # ========================================================================
    # GLOBAL QUESTION OVERLAP CLEANUP
    # ========================================================================

    (
        complexity_train,
        complexity_validation,
        complexity_test,
    ) = remove_cross_split_question_overlap(
        complexity_train,
        complexity_validation,
        complexity_test,
    )

    # ========================================================================
    # SORT FOR DETERMINISM
    # ========================================================================

    complexity_train.sort(
        key=lambda x: (
            normalize_question(
                x["question"]
            ),
            x["id"],
        )
    )

    complexity_validation.sort(
        key=lambda x: (
            normalize_question(
                x["question"]
            ),
            x["id"],
        )
    )

    complexity_test.sort(
        key=lambda x: (
            normalize_question(
                x["question"]
            ),
            x["id"],
        )
    )

    # ========================================================================
    # VALIDATE COMPLEXITY LABELS
    # ========================================================================

    allowed_labels = {
        "simple",
        "multi-hop",
    }

    validate_labels(
        complexity_train,
        allowed_labels,
        "Complexity train",
    )

    validate_labels(
        complexity_validation,
        allowed_labels,
        "Complexity validation",
    )

    validate_labels(
        complexity_test,
        allowed_labels,
        "Complexity test",
    )

    # ========================================================================
    # SIMPLE / MULTI OVERLAP
    # ========================================================================

    simple_questions = question_set(
        simple
    )

    multi_questions = (
        question_set(
            multi_train_unique
            + multi_dev_unique
        )
    )

    overlap = (
        simple_questions
        & multi_questions
    )

    print()
    print(
        f"Simple/multi overlapping questions: "
        f"{len(overlap):,}"
    )

    if overlap:

        raise RuntimeError(
            "Simple/multi-hop question "
            "overlap detected."
        )

    # ========================================================================
    # QUESTION LEAKAGE CHECK
    # ========================================================================

    overlap = check_question_overlap(
        complexity_train,
        complexity_validation,
        complexity_test,
    )

    print()
    print(
        "Complexity cross-split overlap:"
    )

    for key, value in overlap.items():

        print(
            f"  {key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Complexity question leakage "
                f"detected in {key}."
            )

    # ========================================================================
    # PARENT LEAKAGE
    # ========================================================================

    # Simple questions have unique parent IDs.
    # MuSiQue parent IDs are checked explicitly.
    print()
    print(
        "Complexity parent leakage:"
    )

    overlap = check_parent_leakage(
        complexity_train,
        complexity_validation,
        complexity_test,
    )

    for key, value in overlap.items():

        print(
            f"  {key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Complexity parent leakage "
                f"detected in {key}."
            )

    print(
        "  PASS — No parent-level leakage."
    )

    # ========================================================================
    # DISTRIBUTIONS
    # ========================================================================

    complexity_labels = [
        "simple",
        "multi-hop",
    ]

    print_distribution(
        "COMPLEXITY TRAIN DISTRIBUTION",
        complexity_train,
        complexity_labels,
    )

    print_distribution(
        "COMPLEXITY VALIDATION DISTRIBUTION",
        complexity_validation,
        complexity_labels,
    )

    print_distribution(
        "COMPLEXITY FINAL TEST DISTRIBUTION",
        complexity_test,
        complexity_labels,
    )

    # ========================================================================
    # SAVE
    # ========================================================================

    complexity_dir = (
        OUTPUT_DIR
        / "complexity"
    )

    write_jsonl(
        complexity_train,
        complexity_dir
        / "train.jsonl",
    )

    write_jsonl(
        complexity_validation,
        complexity_dir
        / "validation.jsonl",
    )

    write_jsonl(
        complexity_test,
        complexity_dir
        / "test.jsonl",
    )

    print()
    print(
        f"Saved: "
        f"{complexity_dir / 'train.jsonl'}"
    )

    print(
        f"Saved: "
        f"{complexity_dir / 'validation.jsonl'}"
    )

    print(
        f"Saved: "
        f"{complexity_dir / 'test.jsonl'}"
    )


# ============================================================================
# FINAL VALIDATION
# ============================================================================

def final_validation() -> None:

    print("=" * 80)
    print("FINAL DATASET VALIDATION")
    print("=" * 80)

    # ------------------------------------------------------------------------
    # Complexity
    # ------------------------------------------------------------------------

    complexity_dir = (
        OUTPUT_DIR
        / "complexity"
    )

    complexity_train = read_jsonl(
        complexity_dir
        / "train.jsonl"
    )

    complexity_validation = read_jsonl(
        complexity_dir
        / "validation.jsonl"
    )

    complexity_test = read_jsonl(
        complexity_dir
        / "test.jsonl"
    )

    validate_labels(
        complexity_train,
        {
            "simple",
            "multi-hop",
        },
        "Final complexity train",
    )

    validate_labels(
        complexity_validation,
        {
            "simple",
            "multi-hop",
        },
        "Final complexity validation",
    )

    validate_labels(
        complexity_test,
        {
            "simple",
            "multi-hop",
        },
        "Final complexity test",
    )

    complexity_overlap = (
        check_question_overlap(
            complexity_train,
            complexity_validation,
            complexity_test,
        )
    )

    # ------------------------------------------------------------------------
    # Hop
    # ------------------------------------------------------------------------

    hop_dir = (
        OUTPUT_DIR
        / "hop"
    )

    hop_train = read_jsonl(
        hop_dir
        / "train.jsonl"
    )

    hop_validation = read_jsonl(
        hop_dir
        / "validation.jsonl"
    )

    hop_test = read_jsonl(
        hop_dir
        / "test.jsonl"
    )

    validate_labels(
        hop_train,
        {
            "2-hop",
            "3-hop",
            "4-hop",
        },
        "Final hop train",
    )

    validate_labels(
        hop_validation,
        {
            "2-hop",
            "3-hop",
            "4-hop",
        },
        "Final hop validation",
    )

    validate_labels(
        hop_test,
        {
            "2-hop",
            "3-hop",
            "4-hop",
        },
        "Final hop test",
    )

    hop_overlap = (
        check_question_overlap(
            hop_train,
            hop_validation,
            hop_test,
        )
    )

    print()
    print(
        "FINAL COMPLEXITY LEAKAGE CHECK"
    )

    for key, value in (
        complexity_overlap.items()
    ):

        print(
            f"{key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Final complexity leakage "
                "detected."
            )

    print(
        "PASS — No complexity question overlap."
    )

    print()
    print(
        "FINAL HOP LEAKAGE CHECK"
    )

    for key, value in (
        hop_overlap.items()
    ):

        print(
            f"{key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Final hop leakage detected."
            )

    print(
        "PASS — No hop question overlap."
    )

    # ------------------------------------------------------------------------
    # Parent leakage
    # ------------------------------------------------------------------------

    print()
    print(
        "FINAL HOP PARENT LEAKAGE CHECK"
    )

    hop_parent_overlap = (
        check_parent_leakage(
            hop_train,
            hop_validation,
            hop_test,
        )
    )

    for key, value in (
        hop_parent_overlap.items()
    ):

        print(
            f"{key:<25}: {value}"
        )

        if value != 0:

            raise RuntimeError(
                "Final hop parent leakage "
                "detected."
            )

    print(
        "PASS — No hop parent leakage."
    )


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:

    set_seed()

    print("=" * 80)
    print(
        "PreQRAG — Production Query Dataset Preparation"
    )
    print("=" * 80)

    print()
    print(
        "Strategy:"
    )

    print(
        "  Simple       = natural single-hop questions"
    )

    print(
        "  Multi-hop    = MuSiQue 2/3/4-hop questions"
    )

    print(
        "  Hop model    = MuSiQue 2/3/4-hop only"
    )

    print()
    print(
        "Rules:"
    )

    print(
        "  No SMOTE"
    )

    print(
        "  No synthetic examples"
    )

    print(
        "  No embeddings"
    )

    print(
        "  No neural networks"
    )

    print(
        "  No MuSiQue test-set usage"
    )

    print(
        "  Parent-level leakage prevention"
    )

    print(
        "  Global duplicate removal"
    )

    print(
        f"  Random seed = {SEED}"
    )

    print()

    ensure_directories()

    # ========================================================================
    # LOAD DATA
    # ========================================================================

    single_hop = (
        load_single_hop_questions()
    )

    musique_train, musique_dev = (
        load_musique()
    )

    print()
    print("=" * 80)
    print("SOURCE DATA")
    print("=" * 80)

    print(
        f"Single-hop records : "
        f"{len(single_hop):,}"
    )

    print(
        f"MuSiQue train      : "
        f"{len(musique_train):,}"
    )

    print(
        f"MuSiQue dev        : "
        f"{len(musique_dev):,}"
    )

    # ========================================================================
    # BUILD HOP DATASET
    # ========================================================================

    build_hop_dataset(
        musique_train,
        musique_dev,
    )

    # ========================================================================
    # BUILD COMPLEXITY DATASET
    # ========================================================================

    build_complexity_dataset(
        single_hop,
        musique_train,
        musique_dev,
    )

    # ========================================================================
    # FINAL VALIDATION
    # ========================================================================

    final_validation()

    # ========================================================================
    # COMPLETE
    # ========================================================================

    print()
    print("=" * 80)
    print(
        "PRODUCTION DATASET PREPARATION COMPLETE"
    )
    print("=" * 80)

    print()
    print(
        "Output:"
    )

    print(
        OUTPUT_DIR
    )

    print()
    print(
        "Complexity:"
    )

    print(
        OUTPUT_DIR
        / "complexity"
        / "train.jsonl"
    )

    print(
        OUTPUT_DIR
        / "complexity"
        / "validation.jsonl"
    )

    print(
        OUTPUT_DIR
        / "complexity"
        / "test.jsonl"
    )

    print()
    print(
        "Hop:"
    )

    print(
        OUTPUT_DIR
        / "hop"
        / "train.jsonl"
    )

    print(
        OUTPUT_DIR
        / "hop"
        / "validation.jsonl"
    )

    print(
        OUTPUT_DIR
        / "hop"
        / "test.jsonl"
    )

    print()
    print(
        "NEXT STEP:"
    )

    print(
        "Train the production classical ML "
        "complexity classifier."
    )


if __name__ == "__main__":
    main()
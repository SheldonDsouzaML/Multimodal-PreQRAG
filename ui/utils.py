from __future__ import annotations

import html
import os
import pickle
from collections import defaultdict
from pathlib import Path

import streamlit as st


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parents[1]

VECTORSTORE_DIR = (
    PROJECT_ROOT
    / "vectorstore"
)

FAISS_PATH = (
    VECTORSTORE_DIR
    / "faiss.index"
)

METADATA_PATH = (
    VECTORSTORE_DIR
    / "metadata.pkl"
)


# ============================================================
# TEXT
# ============================================================

def escape(value) -> str:

    return html.escape(
        "" if value is None else str(value),
        quote=True,
    )


def normalize_source_name(
    source,
) -> str:

    if not source:
        return "Unknown"

    return (
        os.path.basename(
            str(source)
        )
        or str(source)
    )


def clean_display_filename(source, max_len: int = 34) -> str:
    """Cleans up long download prefixes, hashes, and formats long filenames for clean UI display."""
    if not source:
        return "Unknown Document"
    base = os.path.basename(str(source))
    import re
    # Remove random hashes like _38beefe2f2ecb63648c3bc08bce4e0ab
    cleaned = re.sub(r"_[a-f0-9]{20,40}", "", base)
    # Remove web scrape domain prefixes like ilide.info-danka-t-
    cleaned = re.sub(r"^[a-z0-9\.\-]+?-([a-z])", r"\1", cleaned)
    if len(cleaned) <= max_len:
        return cleaned
    ext = os.path.splitext(cleaned)[1]
    name = os.path.splitext(cleaned)[0]
    avail = max_len - len(ext) - 3
    if avail > 8:
        p1 = name[:avail // 2]
        p2 = name[-(avail - len(p1)):]
        return f"{p1}...{p2}{ext}"
    return cleaned[:max_len - 3] + "..." + ext


def truncate_text(
    text,
    max_chars=240,
) -> str:

    text = " ".join(
        str(
            text or ""
        ).split()
    )

    if len(text) <= max_chars:
        return text

    return (
        text[
            :max_chars - 3
        ].rstrip()
        + "..."
    )


# ============================================================
# METADATA (Zero PyArrow C++ serialization to eliminate crashes)
# ============================================================

_METADATA_CACHE: dict = {"mtime": 0.0, "data": []}


def clear_vector_metadata_cache():
    global _METADATA_CACHE
    _METADATA_CACHE = {"mtime": 0.0, "data": []}


def load_vector_metadata() -> list:
    global _METADATA_CACHE

    if not METADATA_PATH.exists():
        return []

    try:
        current_mtime = METADATA_PATH.stat().st_mtime
        if _METADATA_CACHE["mtime"] == current_mtime and _METADATA_CACHE["data"]:
            return _METADATA_CACHE["data"]

        with METADATA_PATH.open("rb") as file:
            metadata = pickle.load(file)

        if isinstance(metadata, list):
            _METADATA_CACHE = {"mtime": current_mtime, "data": metadata}
            return metadata

    except Exception as e:
        print(f"[ui/utils] Notice loading metadata: {e}")
        return []

    return []


# ============================================================
# CORPUS STATS
# ============================================================

def corpus_stats(
    metadata=None,
):

    if metadata is None:
        metadata = load_vector_metadata()

    sources = set()

    words = 0

    type_counts = {}

    for item in metadata:

        source = normalize_source_name(
            item.get(
                "source"
            )
        )

        sources.add(source)

        content = str(
            item.get(
                "content",
                "",
            )
        )

        words += len(
            content.split()
        )

        document_type = str(
            item.get(
                "type",
                "unknown",
            )
        ).lower()

        type_counts[
            document_type
        ] = (
            type_counts.get(
                document_type,
                0,
            )
            + 1
        )

    return {
        "index_ready": (
            FAISS_PATH.exists()
            and METADATA_PATH.exists()
            and bool(metadata)
        ),
        "documents": len(sources),
        "chunks": len(metadata),
        "words": words,
        "types": type_counts,
    }


# ============================================================
# DOCUMENT GROUPING
# ============================================================

def documents_by_source(
    metadata,
):

    grouped = defaultdict(
        lambda: {
            "source": "Unknown",
            "type": "unknown",
            "chunks": 0,
            "words": 0,
            "preview": "",
        }
    )

    for item in metadata:

        source = normalize_source_name(
            item.get(
                "source"
            )
        )

        record = grouped[source]

        record["source"] = source

        record["type"] = str(
            item.get(
                "type",
                "unknown",
            )
        ).lower()

        record["chunks"] += 1

        content = str(
            item.get(
                "content",
                "",
            )
        )

        record["words"] += len(
            content.split()
        )

        if not record["preview"]:

            record["preview"] = truncate_text(
                content,
                180,
            )

    return sorted(
        grouped.values(),
        key=lambda item:
            item["source"].lower(),
    )


# ============================================================
# RETRIEVED DOCUMENT HELPERS
# ============================================================

def get_document_source(
    document,
):

    if isinstance(
        document,
        dict,
    ):

        source = (
            document.get("source")
            or document.get("filename")
            or document.get("document")
            or document.get("name")
        )

        return normalize_source_name(
            source
        )

    return normalize_source_name(
        document
    )


def get_document_text(
    document,
):

    if isinstance(
        document,
        dict,
    ):

        return str(
            document.get("text")
            or document.get("content")
            or document.get("chunk")
            or ""
        )

    return str(
        document or ""
    )


def get_document_page(
    document,
):

    if not isinstance(
        document,
        dict,
    ):

        return None

    return (
        document.get("page")
        or document.get("page_number")
        or document.get("page_num")
    )


def get_document_score(
    document,
):

    if not isinstance(
        document,
        dict,
    ):

        return None

    return (
        document.get("rerank_score")
        or document.get("score")
        or document.get("similarity")
    )
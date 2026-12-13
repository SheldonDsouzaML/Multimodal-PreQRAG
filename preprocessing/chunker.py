# preprocessing/chunker.py

from __future__ import annotations

import re
from typing import Any, Dict, List


class DocumentChunker:
    """
    PreQRAG Sentence-Aware Token-Bounded Chunker (SIGIR '25 Paper Section 2.3).
    - Respects ~512 token / ~1400 character boundaries with semantic overlap.
    - Pure Python implementation: zero heavy dependencies, lightning fast, 100% stable.
    - Preserves document source, page number, and chunk identifiers for exact citation.
    """

    def __init__(
        self,
        chunk_size: int = 1400,
        chunk_overlap: int = 200,
    ):
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and smaller than chunk_size.")

        self.chunk_size = int(chunk_size)
        self.chunk_overlap = int(chunk_overlap)

    def _split_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return []

        if len(text) <= self.chunk_size:
            return [text]

        # Priority separators: paragraphs, newlines, sentence endings, semicolons, words
        separators = ["\n\n", "\n", ". ", "? ", "! ", "; ", " "]

        def recursive_split(chunk: str, sep_idx: int) -> List[str]:
            if len(chunk) <= self.chunk_size or sep_idx >= len(separators):
                # If still too long, hard-slice
                if len(chunk) > self.chunk_size:
                    parts = []
                    step = max(1, self.chunk_size - self.chunk_overlap)
                    for start in range(0, len(chunk), step):
                        part = chunk[start : start + self.chunk_size].strip()
                        if part:
                            parts.append(part)
                    return parts
                return [chunk] if chunk.strip() else []

            sep = separators[sep_idx]
            splits = chunk.split(sep)
            results = []
            curr = ""

            for part in splits:
                candidate = (curr + sep + part).strip() if curr else part.strip()
                if len(candidate) <= self.chunk_size:
                    curr = candidate
                else:
                    if curr:
                        results.append(curr)
                    # If part itself is larger than chunk_size, split with next separator
                    if len(part) > self.chunk_size:
                        sub_splits = recursive_split(part, sep_idx + 1)
                        results.extend(sub_splits)
                        curr = ""
                    else:
                        curr = part.strip()

            if curr and curr.strip():
                results.append(curr.strip())

            return results

        raw_chunks = recursive_split(text, 0)

        # Apply overlap between consecutive chunks if desired
        if self.chunk_overlap > 0 and len(raw_chunks) > 1:
            overlapped = []
            for i, c in enumerate(raw_chunks):
                if i > 0:
                    prev = raw_chunks[i - 1]
                    # Reserve room for the separator and overlap so each
                    # output remains within the configured character limit.
                    available = max(0, self.chunk_size - len(c) - 4)
                    overlap_length = min(self.chunk_overlap, available)
                    overlap_prefix = prev[-overlap_length:].strip() if overlap_length else ""
                    if overlap_prefix and not c.startswith(overlap_prefix):
                        c = f"...{overlap_prefix} {c}"
                overlapped.append(c)
            return overlapped

        return raw_chunks

    def chunk_document(self, document: Dict[str, Any]) -> List[Dict[str, Any]]:
        source = document.get("source", "Unknown")
        doc_type = document.get("type", "document")
        pages = document.get("pages")

        chunk_documents = []
        global_idx = 0

        # If document has structured pages (PDF / DOCX)
        if pages and isinstance(pages, list):
            for page_info in pages:
                page_text = (page_info.get("content") or "").strip()
                page_num = page_info.get("page", 1)

                if not page_text:
                    continue

                page_chunks = self._split_text(page_text)
                page_image = page_info.get("image_path") or document.get("image_path")
                for chunk in page_chunks:
                    chunk_clean = chunk.strip()
                    if chunk_clean:
                        chunk_dict = {
                            "chunk_id": global_idx,
                            "content": chunk_clean,
                            "source": source,
                            "page": page_num,
                            "type": doc_type,
                        }
                        if page_image:
                            chunk_dict["image_path"] = page_image
                        chunk_documents.append(chunk_dict)
                        global_idx += 1
        else:
            # Single text blob
            text = (document.get("content") or "").strip()
            page_num = document.get("page", 1)
            doc_image = document.get("image_path")

            if text:
                chunks = self._split_text(text)
                for chunk in chunks:
                    chunk_clean = chunk.strip()
                    if chunk_clean:
                        chunk_dict = {
                            "chunk_id": global_idx,
                            "content": chunk_clean,
                            "source": source,
                            "page": page_num,
                            "type": doc_type,
                        }
                        if doc_image:
                            chunk_dict["image_path"] = doc_image
                        chunk_documents.append(chunk_dict)
                        global_idx += 1

        return chunk_documents
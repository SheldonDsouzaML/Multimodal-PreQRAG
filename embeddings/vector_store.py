# embeddings/vector_store.py

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional
import faiss
import numpy as np


class VectorStore:
    """
    FAISS-based Vector Store with metadata indexing and cosine similarity (IndexFlatIP).
    """

    def __init__(self):
        self.index = None
        self.metadata: List[Dict[str, Any]] = []
        self.dimension: Optional[int] = None

    def add_documents(
        self,
        embeddings: np.ndarray,
        chunk_documents: List[Dict[str, Any]]
    ):
        embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

        if self.index is None:
            self.dimension = embeddings.shape[1]
            self.index = faiss.IndexFlatIP(self.dimension)

        self.index.add(embeddings)
        self.metadata.extend(chunk_documents)

    def clear(self):
        self.index = None
        self.metadata = []
        self.dimension = None

    def save(
        self,
        faiss_path: Path | str,
        metadata_path: Path | str
    ):
        faiss_path = Path(faiss_path)
        metadata_path = Path(metadata_path)

        faiss_path.parent.mkdir(parents=True, exist_ok=True)

        tmp_faiss = faiss_path.with_suffix(".tmp")
        tmp_meta = metadata_path.with_suffix(".tmp")

        if self.index is not None:
            faiss.write_index(self.index, str(tmp_faiss))
        else:
            d = self.dimension or 768
            empty_idx = faiss.IndexFlatIP(d)
            faiss.write_index(empty_idx, str(tmp_faiss))

        with open(tmp_meta, "wb") as f:
            pickle.dump(self.metadata, f, protocol=pickle.HIGHEST_PROTOCOL)

        # Atomic rename
        if tmp_faiss.exists():
            tmp_faiss.replace(faiss_path)
        if tmp_meta.exists():
            tmp_meta.replace(metadata_path)

    def load(
        self,
        faiss_path: Path | str,
        metadata_path: Path | str
    ):
        faiss_path = Path(faiss_path)
        metadata_path = Path(metadata_path)

        if not faiss_path.exists() or not metadata_path.exists():
            raise FileNotFoundError(
                "Vectorstore files are missing. Index documents before asking questions."
            )

        self.index = faiss.read_index(str(faiss_path))

        with open(metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        self.dimension = self.index.d

    def search(
        self,
        query_embedding: np.ndarray | List[float],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        if self.index is None or not self.metadata or self.index.ntotal == 0:
            return []

        top_k = min(int(top_k), int(self.index.ntotal))
        if top_k <= 0:
            return []

        query_embedding = np.ascontiguousarray(
            [query_embedding],
            dtype=np.float32
        )

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if 0 <= idx < len(self.metadata):
                results.append({
                    "score": float(score),
                    "document": self.metadata[idx]
                })

        return results

# retrieval/bm25_search.py

from __future__ import annotations
from typing import Any, Dict, List, Optional
from rank_bm25 import BM25Okapi


class BM25Retriever:
    """
    PreQRAG Sparse BM25 Lexical Retriever (Section 2.3).
    Performs fast keyword-based lexical retrieval over document chunks.
    """

    def __init__(
        self,
        chunk_documents: Optional[List[Dict[str, Any]]] = None,
        corpus_metadata: Optional[List[Dict[str, Any]]] = None,
    ):
        raw_docs = chunk_documents if chunk_documents is not None else (corpus_metadata or [])
        self.documents = [
            doc for doc in raw_docs
            if isinstance(doc, dict) and doc.get("content")
        ]

        corpus = [
            str(doc["content"]).lower().split()
            for doc in self.documents
        ]

        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(
        self,
        query: str,
        top_k: int = 10,
    ) -> List[Dict[str, Any]]:
        if not self.documents or self.bm25 is None:
            return []

        tokenized_query = str(query).lower().split()
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)
        ranked = sorted(
            zip(scores, self.documents),
            reverse=True,
            key=lambda x: x[0]
        )

        return [
            {
                "score": float(score),
                "document": doc,
            }
            for score, doc in ranked[:top_k]
        ]

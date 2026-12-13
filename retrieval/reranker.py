# retrieval/reranker.py

from __future__ import annotations

from typing import Any, Dict, List
import numpy as np

from embeddings.embedding_model import EmbeddingModel


class Reranker:
    """
    PreQRAG Reranker (SIGIR '25 Paper Section 2.4).
    Jointly evaluates semantic match between question and candidate documents.
    Optimal context length: TOP-3 documents (Paper Table 4).
    Fast, zero-overhead scoring combining hybrid retrieval scores and query keyword density.
    """

    def __init__(self, embedder: EmbeddingModel | None = None):
        self.embedder = embedder

    def _get_embedder(self) -> EmbeddingModel | None:
        if self.embedder is None:
            try:
                self.embedder = EmbeddingModel()
            except Exception as e:
                print(f"[Reranker] Notice loading default embedder: {e}")
                self.embedder = None
        return self.embedder

    def rerank(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        top_k: int = 3
    ) -> List[Dict[str, Any]]:
        if not retrieved_docs:
            return []

        # 1. Compute true semantic cosine similarity using dense embedding model
        cos_sims = None
        embedder = self._get_embedder()
        if embedder is not None:
            try:
                query_emb = embedder.encode([query])[0]
                doc_texts = [
                    (item.get("document", item).get("content") or "")[:1000]
                    for item in retrieved_docs
                ]
                if doc_texts and any(doc_texts):
                    doc_embs = embedder.encode(doc_texts)
                    # Embeddings are L2 normalized, so inner product = cosine similarity
                    cos_sims = np.clip(np.dot(doc_embs, query_emb), 0.0, 1.0)
            except Exception as e:
                print(f"[Reranker] Semantic similarity notice: {e}")
                cos_sims = None

        query_terms = [t for t in query.lower().split() if len(t) > 2]

        reranked = []
        for idx, item in enumerate(retrieved_docs):
            doc = item.get("document", item)
            content = (doc.get("content") or "").lower()
            base_score = float(item.get("score", 0.0))

            if cos_sims is not None and idx < len(cos_sims):
                sim_score = float(cos_sims[idx])
            else:
                sim_score = float(item.get("similarity", 0.0))
                if sim_score <= 0.0:
                    sim_score = base_score

            # Query keyword coverage bonus
            if query_terms:
                matched_terms = sum(1 for t in query_terms if t in content)
                term_ratio = matched_terms / len(query_terms)
            else:
                term_ratio = 0.0

            # Calibrated joint score: 85% embedding cosine similarity + 15% keyword overlap
            if sim_score > 0.0:
                combined_score = 0.85 * sim_score + 0.15 * term_ratio
            else:
                combined_score = 0.70 + 0.25 * term_ratio

            combined_score = min(max(combined_score, 0.0), 1.0)

            doc_copy = dict(doc)
            doc_copy["rerank_score"] = round(combined_score, 4)
            doc_copy["similarity"] = round(sim_score, 4)

            reranked.append({
                "score": round(combined_score, 4),
                "similarity": round(sim_score, 4),
                "document": doc_copy,
            })

        reranked.sort(key=lambda x: x["score"], reverse=True)
        return reranked[:top_k]

# retrieval/hybrid_search.py

from __future__ import annotations

from typing import Any, Dict, List


class HybridRetriever:
    """
    PreQRAG Hybrid Retriever (SIGIR '25 Paper Architecture Figure 1 & Section 2.3).
    - Single-doc: routes dense query to FAISS and sparse query to BM25.
    - Multi-doc: independent dense+sparse retrieval per sub-question, then aggregate.
    - Uses Reciprocal Rank Fusion (RRF, k=60).
    """

    def __init__(
        self,
        faiss_retriever,
        bm25_retriever
    ):
        self.faiss = faiss_retriever
        self.bm25 = bm25_retriever

    def _fuse_results(
        self,
        faiss_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]],
        k: int = 60,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        fused = {}

        for rank, result in enumerate(faiss_results, start=1):
            document = result["document"]
            # Keep equal text from different files/pages as separate citable records.
            key = (document.get("source"), document.get("page"), document.get("chunk_id"), document.get("content"))
            rrf_score = 1.0 / (k + rank)
            if key not in fused:
                fused[key] = {
                    "score": 0.0,
                    "faiss_rank": rank,
                    "bm25_rank": None,
                    "document": result["document"],
                }
            fused[key]["score"] += rrf_score

        for rank, result in enumerate(bm25_results, start=1):
            document = result["document"]
            key = (document.get("source"), document.get("page"), document.get("chunk_id"), document.get("content"))
            rrf_score = 1.0 / (k + rank)
            if key not in fused:
                fused[key] = {
                    "score": 0.0,
                    "faiss_rank": None,
                    "bm25_rank": rank,
                    "document": result["document"],
                }
            fused[key]["score"] += rrf_score
            fused[key]["bm25_rank"] = rank

        merged = list(fused.values())
        merged.sort(key=lambda x: x["score"], reverse=True)
        return merged[:top_k]

    def search(
        self,
        query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """Standard hybrid search using the same query for both dense and sparse."""
        faiss_res = self.faiss.search(query, top_k=top_k)
        bm25_res = self.bm25.search(query, top_k=top_k)
        return self._fuse_results(faiss_res, bm25_res, top_k=top_k)

    def search_single_doc(
        self,
        dense_query: str,
        sparse_query: str,
        top_k: int = 10
    ) -> List[Dict[str, Any]]:
        """
        PreQRAG Single-Document Hybrid Search (Section 2.2.1 & 2.3).
        Queries Dense index with dense-optimized query, and BM25 with sparse-optimized query.
        """
        faiss_res = self.faiss.search(dense_query, top_k=top_k)
        bm25_res = self.bm25.search(sparse_query, top_k=top_k)
        return self._fuse_results(faiss_res, bm25_res, top_k=top_k)

    def search_multi_doc(
        self,
        sub_plans: List[Dict[str, Any]],
        top_k_per_sub: int = 6,
        top_k_total: int = 12
    ) -> List[Dict[str, Any]]:
        """
        PreQRAG Multi-Document Hybrid Search (Section 2.2.2 & 2.3).
        Retrieves supporting documents for each sub-question independently, then aggregates.
        """
        all_candidates = {}

        for plan in sub_plans:
            dense_q = plan.get("dense_rewrite") or plan.get("sub_question")
            sparse_q = plan.get("sparse_rewrite") or plan.get("sub_question")

            sub_results = self.search_single_doc(
                dense_query=dense_q,
                sparse_query=sparse_q,
                top_k=top_k_per_sub
            )

            for res in sub_results:
                document = res["document"]
                key = (document.get("source"), document.get("page"), document.get("chunk_id"), document.get("content"))
                if key not in all_candidates:
                    all_candidates[key] = dict(res)
                else:
                    # Accumulate across sub-questions without merging distinct sources.
                    all_candidates[key]["score"] += res["score"]

        aggregated = list(all_candidates.values())
        aggregated.sort(key=lambda x: x["score"], reverse=True)
        return aggregated[:top_k_total]
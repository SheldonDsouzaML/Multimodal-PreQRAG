import unittest

from retrieval.hybrid_search import HybridRetriever


class HybridRetrievalFusionTests(unittest.TestCase):
    def setUp(self):
        self.retriever = HybridRetriever(faiss_retriever=None, bm25_retriever=None)

    def test_same_passage_from_both_retrievers_gets_combined_rrf_score(self):
        document = {"source": "guide.pdf", "page": 2, "chunk_id": 3, "content": "Shared evidence"}
        results = self.retriever._fuse_results(
            [{"document": document, "score": 0.9}],
            [{"document": dict(document), "score": 4.0}],
            k=60,
            top_k=5,
        )
        self.assertEqual(len(results), 1)
        self.assertAlmostEqual(results[0]["score"], 2 / 61)
        self.assertEqual(results[0]["faiss_rank"], 1)
        self.assertEqual(results[0]["bm25_rank"], 1)

    def test_identical_text_from_different_sources_remains_citable(self):
        first = {"source": "one.pdf", "page": 1, "chunk_id": 0, "content": "Identical passage"}
        second = {"source": "two.pdf", "page": 7, "chunk_id": 0, "content": "Identical passage"}
        results = self.retriever._fuse_results(
            [{"document": first, "score": 0.8}, {"document": second, "score": 0.7}],
            [],
            top_k=5,
        )
        self.assertEqual(len(results), 2)
        self.assertEqual({item["document"]["source"] for item in results}, {"one.pdf", "two.pdf"})


if __name__ == "__main__":
    unittest.main()

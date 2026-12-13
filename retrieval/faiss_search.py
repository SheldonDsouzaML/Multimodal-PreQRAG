# retrieval/faiss_search.py

from embeddings.embedding_model import EmbeddingModel


class FaissRetriever:

    def __init__(
        self,
        vector_store,
        embedding_model=None
    ):

        self.vector_store = vector_store

        self.embedding_model = (
            embedding_model
            or EmbeddingModel()
        )

    def search(
        self,
        query,
        top_k=10
    ):

        query_embedding = (
            self.embedding_model
            .encode(query)[0]
        )

        results = self.vector_store.search(
            query_embedding,
            top_k
        )

        return results
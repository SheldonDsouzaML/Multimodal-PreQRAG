# services/rag_service.py

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from embeddings.embedding_model import EmbeddingModel
from embeddings.vector_store import VectorStore
from llm.answer_generator import AnswerGenerator
from preqrag.query_planner import QueryPlanner
from retrieval.bm25_search import BM25Retriever
from retrieval.faiss_search import FaissRetriever
from retrieval.hybrid_search import HybridRetriever
from retrieval.reranker import Reranker
from ingestion.ocr_processor import OCRProcessor

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VECTORSTORE_DIR = PROJECT_ROOT / "vectorstore"
FAISS_PATH = VECTORSTORE_DIR / "faiss.index"
METADATA_PATH = VECTORSTORE_DIR / "metadata.pkl"


class RAGService:
    """
    Multimodal PreQRAG Orchestrator (SIGIR '25 Paper Architecture).
    Coordinates:
    1. Question Classification (ML model + structural safety checks)
    2. Question Rewriting & Query Decomposition (Dual sparse/dense or multi-hop sub-queries)
    3. Multimodal Query Handling (Text + attached image/diagram OCR & visual enrichment)
    4. Targeted Hybrid Retrieval (FAISS + BM25 RRF fusion)
    5. Semantic Cross-Scoring Reranking (TOP-3 optimal context cutoff)
    6. Grounded Answer Generation (Prompt B with greedy decoding)
    """

    def __init__(self):
        self._embedder: Optional[EmbeddingModel] = None
        self.vector_db = VectorStore()
        self.faiss_retriever: Optional[FaissRetriever] = None
        self.bm25_retriever: Optional[BM25Retriever] = None
        self.hybrid: Optional[HybridRetriever] = None
        self._reranker: Optional[Reranker] = None
        self.generator = AnswerGenerator()
        self._ocr: Optional[OCRProcessor] = None

        # Load vector metadata lazily. Embedding model weights can be large and
        # may require network access; do not download them merely to open the UI/API.

    @property
    def embedder(self) -> EmbeddingModel:
        if self._embedder is None:
            self._embedder = EmbeddingModel()
        return self._embedder

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker(self.embedder)
        return self._reranker

    @property
    def ocr_processor(self) -> OCRProcessor:
        if self._ocr is None:
            self._ocr = OCRProcessor()
        return self._ocr

    def _ensure_retrievers(self) -> None:
        """Initializes FAISS and BM25 retrievers if indices exist on disk."""
        if FAISS_PATH.exists() and METADATA_PATH.exists():
            try:
                self.vector_db.load(FAISS_PATH, METADATA_PATH)
                if not self.vector_db.metadata or self.vector_db.index is None or self.vector_db.index.ntotal == 0:
                    return
                self.faiss_retriever = FaissRetriever(
                    vector_store=self.vector_db,
                    embedding_model=self.embedder,
                )
                self.bm25_retriever = BM25Retriever(
                    chunk_documents=self.vector_db.metadata
                )
                self.hybrid = HybridRetriever(
                    faiss_retriever=self.faiss_retriever,
                    bm25_retriever=self.bm25_retriever,
                )
            except Exception as e:
                print(f"[RAGService] Notice loading vectorstore: {e}")

    def reload_index(self) -> None:
        """Reloads FAISS and BM25 retrievers from disk without recreating embedding models."""
        self.hybrid = None
        self.faiss_retriever = None
        self.bm25_retriever = None
        self.vector_db = VectorStore()
        self._ensure_retrievers()

    def is_ready(self) -> bool:
        if self.hybrid is not None:
            return bool(self.vector_db.metadata)

        if not FAISS_PATH.exists() or not METADATA_PATH.exists():
            return False

        try:
            if self.vector_db.index is None:
                self.vector_db.load(FAISS_PATH, METADATA_PATH)
            return bool(self.vector_db.metadata) and self.vector_db.index.ntotal > 0
        except Exception as exc:
            print(f"[RAGService] Notice checking vector index: {exc}")
            return False

    def ask(
        self,
        query: str,
        model: Optional[str] = None,
        image_bytes: Optional[bytes] = None,
        image_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        query_str = (query or "").strip()
        ready = self.is_ready()

        # Handle Multimodal Query Input (Image attached to question)
        image_context = ""
        if image_bytes:
            try:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                    tmp.write(image_bytes)
                    tmp_path = tmp.name
                extracted_ocr = self.ocr_processor.extract_text(tmp_path)
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
                if extracted_ocr and not extracted_ocr.startswith("[Multimodal"):
                    image_context = f" [Attached Image Text: {extracted_ocr}]"
                elif image_name:
                    image_context = f" [Attached Image File: {image_name}]"
            except Exception as e:
                print(f"[RAGService] Notice extracting query image OCR: {e}")

        effective_query = (query_str + image_context).strip()
        if not effective_query:
            return {
                "answer": "Please enter a question or upload an image/document to get started.",
                "citations": [],
                "retrieved_docs": [],
                "candidate_docs": [],
                "query_plan": {},
                "is_empty_index": not ready,
            }

        # Conversational / greeting check (only when no image is attached)
        if not image_bytes:
            clean_q = query_str.lower().strip("!?. ")
            greetings = {"hi", "hello", "hey", "greetings", "who are you", "what can you do", "help", "how does this work", "how do you work"}
            if clean_q in greetings:
                total_chunks = len(self.vector_db.metadata) if ready else 0
                if ready:
                    answer = (
                        f"Hello! I am your **Multimodal PreQRAG Assistant** (SIGIR '25 Architecture).\n\n"
                        f"Your knowledge base currently has **{total_chunks} active chunks** indexed and ready for analysis.\n\n"
                        f"You can ask me questions about your documents, compare specifications across files, attach diagrams/images for analysis, "
                        f"and inspect the **Proof of Fetched Data** to verify every cited source and page."
                    )
                else:
                    answer = (
                        "Hello! I am your **Multimodal PreQRAG Assistant** (SIGIR '25 Architecture).\n\n"
                        "I specialize in multimodal question answering, query decomposition, and strictly grounded evidence retrieval.\n\n"
                        "👉 **To get started**, upload your documents (PDF, DOCX, Images, or Text) via the sidebar or Document Hub, "
                        "or click **'📚 Load Demo Documents'** in the sidebar to test immediately!"
                    )
                return {
                    "answer": answer,
                    "citations": [],
                    "retrieved_docs": [],
                    "candidate_docs": [],
                    "query_plan": {
                        "original_query": query_str,
                        "question_type": "conversational",
                        "is_multi_doc": False,
                        "strategy": "conversational-greeting",
                    },
                    "is_empty_index": not ready,
                }

        # Step 1 & 2: PreQRAG Classification & Rewriting
        try:
            plan = QueryPlanner.plan(effective_query)
        except Exception as e:
            print(f"[RAGService] QueryPlanner notice: {e}")
            plan = {
                "original_query": effective_query,
                "question_type": "single-document",
                "is_multi_doc": False,
                "strategy": "fallback",
                "sparse_rewrite": effective_query,
                "dense_rewrite": effective_query,
                "sub_questions": [],
                "sub_plans": [],
            }

        is_multi_doc = plan.get("is_multi_doc", False)

        if not ready:
            prompt = f"""You are the PreQRAG Document Intelligence Assistant.
The user asked: "{effective_query}"

Please provide a helpful, clear, and comprehensive answer to their question.
At the beginning of your response, add a short note that no custom documents are currently uploaded to the PreQRAG index, so this is answered from general AI knowledge, and recommend uploading documents or clicking 'Load Demo Documents' for grounded document analysis."""
            try:
                if image_bytes:
                    gen_res = self.generator.llm.generate_vision(
                        prompt=prompt,
                        image_bytes=image_bytes,
                        temperature=0.3,
                    )
                else:
                    gen_res = self.generator.llm.generate(prompt, temperature=0.3, model=model, max_tokens=600)
            except Exception as e:
                gen_res = "I am ready to assist you. To search your custom files, please upload documents via the sidebar or Document Hub, or click 'Load Demo Documents' to try sample queries."

            return {
                "answer": gen_res,
                "citations": [],
                "retrieved_docs": [],
                "candidate_docs": [],
                "query_plan": plan,
                "is_empty_index": True,
            }

        # Step 3: Hybrid Retrieval (Figure 1 in Research Paper)
        self._ensure_retrievers()
        if not self.hybrid:
            return {
                "answer": "The retrieval index is currently being loaded or is unavailable. Please try again in a moment.",
                "citations": [],
                "retrieved_docs": [],
                "candidate_docs": [],
                "query_plan": plan,
                "is_empty_index": True,
            }

        try:
            if is_multi_doc and plan.get("sub_plans"):
                candidate_docs = self.hybrid.search_multi_doc(
                    sub_plans=plan["sub_plans"],
                    top_k_per_sub=6,
                    top_k_total=12
                )
            elif not is_multi_doc and plan.get("dense_rewrite") and plan.get("sparse_rewrite"):
                candidate_docs = self.hybrid.search_single_doc(
                    dense_query=plan["dense_rewrite"],
                    sparse_query=plan["sparse_rewrite"],
                    top_k=10
                )
            else:
                candidate_docs = self.hybrid.search(
                    query=effective_query,
                    top_k=10
                )
        except Exception as e:
            print(f"[RAGService] Retrieval notice: {e}, falling back to vector search")
            candidate_docs = self.faiss_retriever.search(effective_query, top_k=10) if self.faiss_retriever else []

        # Step 4: Reranking Stage (Section 2.4 & Table 4: TOP-3 optimal context)
        try:
            final_docs = self.reranker.rerank(
                query=effective_query,
                retrieved_docs=candidate_docs,
                top_k=3
            )
        except Exception as e:
            print(f"[RAGService] Reranker notice: {e}, using candidates directly")
            final_docs = candidate_docs[:3]

        # Step 5: Generation Stage (Section 2.5 & Appendix B: Prompt B, greedy decoding)
        try:
            if image_bytes:
                # Multimodal generation with attached image + retrieved document context
                context_str = self.generator.build_context(final_docs)
                vision_prompt = self.generator.build_prompt(effective_query, context_str)
                vision_answer = self.generator.llm.generate_vision(
                    prompt=vision_prompt,
                    image_bytes=image_bytes,
                    temperature=0.0,
                    max_tokens=1200,
                )
                formatted_vision_answer = self.generator._ensure_latex_delimiters(vision_answer.strip())
                citations = self.generator.generate_citations(final_docs)
                response = {
                    "answer": formatted_vision_answer,
                    "citations": citations,
                }
            else:
                response = self.generator.generate_answer(
                    query=effective_query,
                    retrieved_docs=final_docs,
                    model=model,
                )
        except Exception as e:
            print(f"[RAGService] Generation error: {e}")
            response = {
                "answer": f"I retrieved relevant evidence from your documents, but encountered a temporary model generation error: `{e}`. Please try asking again or select a different model in the sidebar.",
                "citations": self.generator.generate_citations(final_docs),
            }

        return {
            "answer": response["answer"],
            "citations": response.get("citations", []),
            "retrieved_docs": final_docs,
            "candidate_docs": candidate_docs,
            "query_plan": plan,
            "is_empty_index": False,
        }

    # Alias for flexibility
    query = ask


# Singleton convenience instance
rag_service = RAGService()

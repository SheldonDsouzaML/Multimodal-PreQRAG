# preqrag/rewriter.py

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

from llm.groq_client import GroqClient


class QuestionRewriter:
    """
    PreQRAG Question Rewriter (SIGIR '25 Paper Section 2.2).
    - Single-document questions:
        1. Sparse-Optimized Rewrite: High keyword density, web-style query for BM25.
        2. Dense-Optimized Rewrite: Concise semantic core, stripped of conversational premises.
    - Multi-document questions:
        Decomposes complex query into 2 (or more) focused, independent sub-questions.
    """

    _llm = None

    @classmethod
    def _get_llm(cls):
        if cls._llm is None:
            try:
                cls._llm = GroqClient()
            except Exception as e:
                print(f"[PreQRAG] Warning initializing Groq in Rewriter: {e}")
                cls._llm = None
        return cls._llm

    @classmethod
    def rewrite_single_document(cls, query: str) -> Dict[str, str]:
        """
        Generates sparse-optimized and dense-optimized rewrites.
        """
        llm = cls._get_llm()
        query_clean = query.strip()

        if llm is not None:
            prompt = f"""You are the Query Rewriter in the PreQRAG retrieval system.
Given the user's single-document question, produce EXACTLY two rewritten versions:
1. "sparse_rewrite": An optimized web-style keyword search query for BM25 sparse retrieval. Maximize key technical terms and search-engine friendly keywords. Strip conversational fluff.
2. "dense_rewrite": An optimized query for dense vector embedding retrieval. Remove personal premises or conversational introductions, keeping a clear, direct, semantically focused question.

Original Question: "{query_clean}"

Respond ONLY with a JSON object in this exact format:
{{
  "sparse_rewrite": "keyword-dense search query here",
  "dense_rewrite": "focused semantic question here"
}}
"""
            try:
                raw = llm.generate(prompt, temperature=0.1, max_tokens=300)
                match = re.search(r"\{.*\}", raw, re.DOTALL)
                if match:
                    data = json.loads(match.group(0))
                    sparse = data.get("sparse_rewrite", "").strip()
                    dense = data.get("dense_rewrite", "").strip()
                    if sparse and dense:
                        return {
                            "sparse_rewrite": sparse,
                            "dense_rewrite": dense,
                        }
            except Exception as e:
                print(f"[PreQRAG] LLM rewrite failed, using fallback: {e}")

        # Rule-based fallback
        # Strip common conversational premises
        conversational_prefixes = [
            r"^(?:can you (?:please )?tell me|could you please tell me|i want to know|i am wondering|i was wondering|tell me about|explain to me|i'm developing new methods for.*?and wondering)\s+",
            r"^(?:please explain|what can you tell me about|do you know)\s+",
        ]
        clean_text = query_clean
        for prefix in conversational_prefixes:
            clean_text = re.sub(prefix, "", clean_text, flags=re.IGNORECASE).strip()

        # Sparse: keywords without punctuation
        sparse_keywords = re.sub(r"[^\w\s-]", " ", clean_text)
        sparse_keywords = " ".join(sparse_keywords.split())

        # Dense: clear question
        dense_q = clean_text if clean_text.endswith("?") else clean_text + "?"

        return {
            "sparse_rewrite": sparse_keywords or query_clean,
            "dense_rewrite": dense_q or query_clean,
        }

    @classmethod
    def decompose_multi_document(cls, query: str) -> List[str]:
        """
        Decomposes a multi-document query into 2 or more focused sub-questions.
        """
        llm = cls._get_llm()
        query_clean = query.strip()

        if llm is not None:
            prompt = f"""You are the Query Decomposition module in the PreQRAG retrieval system.
Given the complex multi-document question, decompose it into 2 or more distinct, self-contained sub-questions.
Each sub-question must be answerable independently by retrieving supporting documents.

Original Question: "{query_clean}"

Respond ONLY with a JSON list of sub-questions in this exact format:
[
  "Sub-question 1",
  "Sub-question 2"
]
"""
            try:
                raw = llm.generate(prompt, temperature=0.1, max_tokens=300)
                match = re.search(r"\[.*\]", raw, re.DOTALL)
                if match:
                    sub_qs = json.loads(match.group(0))
                    if isinstance(sub_qs, list) and len(sub_qs) >= 2:
                        return [str(q).strip() for q in sub_qs if str(q).strip()]
            except Exception as e:
                print(f"[PreQRAG] LLM decomposition failed, using fallback: {e}")

        # Rule-based fallback decomposition
        # Try splitting by conjunctions
        parts = re.split(
            r"\band\b|\bas well as\b|\balso\b|;|\bversus\b|\bvs\.?\b|\bcompared to\b",
            query_clean,
            flags=re.IGNORECASE,
        )
        sub_qs = []
        for part in parts:
            part = part.strip().strip("?,.")
            if len(part.split()) >= 3:
                if not part.lower().startswith(("what", "how", "why", "who", "when", "where", "which", "is", "are", "does")):
                    part = f"What is the details of {part}?"
                else:
                    part = f"{part}?"
                sub_qs.append(part)

        if len(sub_qs) >= 2:
            return sub_qs[:3]

        return [query_clean]

    @staticmethod
    def extract_keywords(text: str) -> str:
        words = re.findall(r"\b\w{3,}\b", text.lower())
        stop_words = {"what", "which", "where", "when", "why", "how", "does", "the", "and", "for", "with", "from", "that", "this", "are", "was", "were", "tell", "about"}
        filtered = [w for w in words if w not in stop_words]
        return " ".join(filtered) if filtered else text

    @classmethod
    def rewrite(cls, query: str, is_multi_doc: bool) -> Dict[str, Any]:
        """
        Unified rewrite method that produces the full PreQRAG query expansion strategy.
        """
        if is_multi_doc:
            sub_questions = cls.decompose_multi_document(query)
            # Use instant rule-based keyword extraction for sub-questions (zero extra LLM latency!)
            sub_plans = []
            for sub_q in sub_questions:
                sub_plans.append({
                    "sub_question": sub_q,
                    "sparse_rewrite": cls.extract_keywords(sub_q),
                    "dense_rewrite": sub_q,
                })

            expanded_queries = [query] + sub_questions
            return {
                "strategy": "multi-document-decomposition",
                "sub_questions": sub_questions,
                "sub_plans": sub_plans,
                "expanded_queries": list(dict.fromkeys(expanded_queries)),
            }
        else:
            rewrites = cls.rewrite_single_document(query)
            expanded_queries = [
                query,
                rewrites["dense_rewrite"],
                rewrites["sparse_rewrite"],
            ]
            return {
                "strategy": "single-document-dual-rewrite",
                "sparse_rewrite": rewrites["sparse_rewrite"],
                "dense_rewrite": rewrites["dense_rewrite"],
                "sub_questions": [],
                "expanded_queries": list(dict.fromkeys(expanded_queries)),
            }

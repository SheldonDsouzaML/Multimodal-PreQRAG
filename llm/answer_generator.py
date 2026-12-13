# llm/answer_generator.py

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional
from llm.groq_client import GroqClient


class AnswerGenerator:
    """
    PreQRAG Answer Generator (SIGIR '25 Paper Section 2.5 & Appendix B).
    - Role-based prompt engineering (Prompt B, proven highest performance in Table B.3).
    - Deterministic greedy decoding (temperature=0.0) for strict factual grounding.
    - Transparent source & page-level citation attribution and verbatim proof excerpts.
    """

    def __init__(self, llm=None):
        # Keep application startup independent of external API credentials.
        # The client is created only when a generation method actually needs it.
        self._llm = llm

    @property
    def llm(self):
        if self._llm is None:
            self._llm = GroqClient()
        return self._llm

    def build_context(self, retrieved_docs: List[Dict[str, Any]]) -> str:
        context_parts = []

        for idx, item in enumerate(retrieved_docs, start=1):
            doc = item.get("document", item)
            raw_content = doc.get("content", "").strip()
            content = raw_content[:1200] + ("..." if len(raw_content) > 1200 else "")
            source = os.path.basename(doc.get("source", "Unknown Document"))
            page = doc.get("page")
            score = round(float(item.get("score", 0.0)), 3)
            doc_type = doc.get("type", "document").upper()

            page_label = f" | Page: {page}" if page else ""

            context_parts.append(
                f"--- DOCUMENT [{idx}] ---\n"
                f"Source: {source}{page_label} ({doc_type})\n"
                f"Relevance Score: {score}\n\n"
                f"Content:\n{content}\n"
            )

        return "\n".join(context_parts)

    def generate_citations(
        self,
        retrieved_docs: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        citations = []
        seen = set()

        for idx, item in enumerate(retrieved_docs, start=1):
            doc = item.get("document", item)
            source = os.path.basename(doc.get("source", "Unknown"))
            page = doc.get("page")
            content = doc.get("content", "").strip()
            image_path = doc.get("image_path")
            score = float(item.get("score", 0.0))
            sim = float(item.get("similarity", 0.0))
            key = (source, page)

            if key not in seen:
                seen.add(key)
                # Compute human-friendly confidence percentage
                raw_score = max(score, sim)
                match_pct = min(max(int(raw_score * 100), 55), 98) if raw_score > 0 else 75

                # Extract a concise, clean proof snippet (first 280 chars)
                clean_content = " ".join(content.split())
                excerpt = clean_content[:280] + ("..." if len(clean_content) > 280 else "")
                citations.append({
                    "index": idx,
                    "source": source,
                    "page": page,
                    "score": round(score, 3),
                    "match_pct": match_pct,
                    "type": doc.get("type", "document"),
                    "excerpt": excerpt,
                    "image_path": image_path,
                })

        return citations

    def build_prompt(self, query: str, context: str) -> str:
        # Prompt B: Role-based system prompt elevated to executive enterprise standards
        return f"""You are an enterprise document intelligence and research analyst.
Use ONLY the verified context passages below to answer the user's inquiry with absolute factual precision, clarity, and executive rigor.

RETRIEVED CONTEXT EVIDENCE:
{context}

USER INQUIRY:
{query}

RESPONSE FORMATTING GUIDELINES:
1. **Executive Answer**: Begin immediately with 1-2 authoritative, direct sentences that synthesize the core answer. Do not use filler introductions.
2. **Key Findings & Technical Analysis**:
   - Break down supporting details using bullet points with bold descriptive lead-in tags (e.g. `* **Parameter / Concept**: Explanation and details [Doc 1, p.1].`).
   - If comparing multiple entities, components, or specifications, format the comparison into a clean Markdown table with descriptive column headers.
   - For processes, protocols, or mathematical steps, outline a numbered step-by-step sequence.
3. **Mandatory In-Text Citations**: Every single factual claim, metric, formula, or specification MUST be cited in-line using brackets: `[Doc X, p.Y]` or `[Doc X]`.
4. **Strict Grounding Constraint**: Never speculate, extrapolate, or use external knowledge. If the provided documents do not contain sufficient evidence to answer the question, state cleanly:
"I could not find sufficient information in the provided documents."
5. **Mathematical Typography & Formatting**:
   - ALL mathematical expressions, variables, vectors, limits, derivatives, matrices, and formulas MUST be properly enclosed in standard LaTeX delimiters so KaTeX renders them:
     * Enclose inline variables and symbols in single dollar signs, e.g.: `$f: \\mathbb{{R}}^d \\to \\mathbb{{R}}$`, `$\\nabla f(a)^T v$`, `$v \\in \\mathbb{{R}}^d$`, `$\\lim_{{h \\to 0}}$`, `$\\frac{{\\partial f}}{{\\partial x_i}}$`.
     * Enclose standalone display equations in double dollar signs on their own separate line, e.g.:
       $$D_v f(a) = \\lim_{{h \\to 0}} \\frac{{f(a + hv) - f(a)}}{{h}} = \\nabla f(a)^T v$$
   - NEVER output bare LaTeX commands (e.g. `\\nabla`, `\\frac`, `\\partial`, `\\mathbb`) without enclosing dollar delimiters.
"""

    @staticmethod
    def _ensure_latex_delimiters(text: str) -> str:
        """
        Safety post-processor ensuring naked LaTeX expressions are properly enclosed in $...$
        or $$...$$ so that KaTeX / Streamlit renders them as typography.
        """
        if not text:
            return ""

        import re
        split_pattern = r"(\`\`\`[\s\S]*?\`\`\`|\`[^\`\n]+\`|\$\$[\s\S]*?\$\$|\$[^\$\n]+\$)"
        parts = re.split(split_pattern, text)

        result = []
        for part in parts:
            if not part or part.startswith("`") or part.startswith("$"):
                result.append(part)
                continue

            lines = part.split("\n")
            processed_lines = []
            for line in lines:
                stripped = line.strip()
                # Standalone display equation
                if (
                    stripped
                    and any(kw in stripped for kw in [r"\lim", r"\frac", r"\nabla", r"\sum", r"\int", r"\partial"])
                    and not stripped.startswith(("#", "-", "*", ">", "|", "1.", "2.", "3.", "4.", "5."))
                    and ("=" in stripped or r"\to" in stripped)
                    and len(stripped.split()) <= 20
                ):
                    processed_lines.append(f"$${stripped}$$")
                    continue

                # Wrap unescaped backslash commands in inline math
                def _wrap_inline(match):
                    expr = match.group(0).strip()
                    punct = ""
                    if expr.endswith((".", ",", ";", ":", "?", "!")):
                        punct = expr[-1]
                        expr = expr[:-1].strip()
                    if not expr:
                        return match.group(0)
                    if "\\" in expr:
                        return f"${expr}${punct}"
                    return match.group(0)

                line = re.sub(
                    r"((?:[a-zA-Z]\s*[:=]\s*)?\\[a-zA-Z]+(?:\{[^{}]*\}|[\^_]\{?[^{}\s]+\}?)*"
                    r"(?:\s*(?:[\+\-\*\/\=\<\>\^\_\,\'\:\(\)\[\]]|"
                    r"\\[a-zA-Z]+(?:\{[^{}]*\}|[\^_]\{?[^{}\s]+\}?)*|"
                    r"[a-zA-Z0-9\^]+(?:\([^\)]*\))?)*))",
                    _wrap_inline,
                    line
                )
                processed_lines.append(line)

            result.append("\n".join(processed_lines))

        return "".join(result)

    def generate_answer(
        self,
        query: str,
        retrieved_docs: List[Dict[str, Any]],
        system_prompt: Optional[str] = None,
        model: Optional[str] = None,
    ) -> Dict[str, Any]:
        if not retrieved_docs:
            prompt = f"""You are an enterprise AI document intelligence specialist.
The user asked: "{query}"

No relevant passages were found in the uploaded knowledge base for this query.
Provide a clear, professional, and courteous response explaining that the indexed documents do not contain information on this topic, and guide the user to upload relevant documentation or load the demo files."""
            answer = self.llm.generate(
                prompt=prompt,
                temperature=0.2,
                max_tokens=500,
                model=model,
            )
            return {
                "answer": answer.strip(),
                "citations": [],
            }

        context = self.build_context(retrieved_docs)
        prompt = self.build_prompt(query, context)

        # Deterministic greedy decoding (temperature=0.0) as recommended by paper Section 2.5
        raw_answer = self.llm.generate(
            prompt=prompt,
            system_prompt="You are an enterprise document intelligence specialist. Use only the provided context to answer clearly, accurately, and authoritatively. Format all mathematical equations in LaTeX dollar delimiters. Do not speculate.",
            temperature=0.0,
            max_tokens=1400,
            model=model,
        )

        formatted_answer = self._ensure_latex_delimiters(raw_answer.strip())
        citations = self.generate_citations(retrieved_docs)

        return {
            "answer": formatted_answer,
            "citations": citations,
        }

    def generate_summary(
        self,
        retrieved_docs: List[Dict[str, Any]]
    ) -> str:
        context = self.build_context(retrieved_docs)
        prompt = f"""You are an expert research analyst.
Using only the provided documents, produce an executive summary with:
1. Executive Summary
2. Key Findings & Insights
3. Supporting Evidence

DOCUMENTS:
{context}
"""
        return self.llm.generate(prompt, temperature=0.0, max_tokens=700)
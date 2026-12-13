# llm/groq_client.py

from __future__ import annotations

import base64
import os
import re
import tempfile
from pathlib import Path
from typing import List, Optional

import dotenv
import httpx
from groq import Groq

dotenv.load_dotenv()

DEFAULT_MODELS = [
    "openai/gpt-oss-120b",
    "qwen/qwen3.8-27b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.6-27b",
    "groq/compound",
    "groq/compound-mini",
]


def _normalize_unicode_for_display(text: str) -> str:
    """
    Normalizes invisible, non-breaking and problematic unicode space/control characters
    to prevent Windows console/system charmap crashes (e.g. \u202f, \u00a0, \u200b).
    Preserves all standard LaTeX math, markdown, and UTF-8 formatting.
    """
    if not text:
        return ""
    # Replace non-breaking / narrow spaces with standard space
    replacements = {
        "\u202f": " ",
        "\u00a0": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u200b": "",  # zero-width space
        "\ufeff": "",  # BOM
        "\u2011": "-",  # non-breaking hyphen
        "\u2010": "-",
        "\u2012": "-",
        "\u2013": "-",
        "\u2014": "--",
        "\u2015": "--",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text


class GroqClient:
    """
    Robust Groq LLM Client with multi-model fallback, Windows SSL resilience,
    and safe token budgeting preventing 429 OTPM errors.
    """

    def __init__(self, model: Optional[str] = None):
        api_key = os.getenv("GROQ_API_KEY")

        if not api_key:
            raise ValueError(
                "GROQ_API_KEY is not set. Add your Groq API key to .env before asking questions."
            )

        # Keep TLS certificate verification enabled (httpx default).
        # A custom CA can be configured through standard SSL_CERT_FILE settings.
        http_client = httpx.Client(timeout=60.0)

        self.client = Groq(
            api_key=api_key,
            http_client=http_client
        )

        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODELS[0])

    @classmethod
    def get_supported_models(cls) -> List[str]:
        return list(DEFAULT_MODELS)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        model: Optional[str] = None,
        max_tokens: int = 750,
    ) -> str:
        """
        Executes generation with fallback across models and token budgeting to avoid 429 limits.
        """
        target_model = model or self.model
        models_to_try = [target_model] + [m for m in DEFAULT_MODELS if m != target_model]

        # Enforce max_tokens <= 750 for 1000 OTPM ceiling compliance
        safe_max_tokens = min(max_tokens, 750)

        messages = []
        if system_prompt:
            messages.append({
                "role": "system",
                "content": system_prompt
            })
        messages.append({
            "role": "user",
            "content": prompt
        })

        last_error = None
        for candidate_model in models_to_try:
            try:
                response = self.client.chat.completions.create(
                    model=candidate_model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=safe_max_tokens,
                )
                content = response.choices[0].message.content or ""

                # Strip internal thought tags from reasoning models
                if "<think>" in content and "</think>" in content:
                    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

                if content.strip():
                    self.model = candidate_model
                    return _normalize_unicode_for_display(content)

            except Exception as e:
                last_error = e
                # Safe ASCII logging
                clean_msg = str(e).encode("ascii", errors="replace").decode("ascii")
                print(f"[GroqClient] Candidate {candidate_model} notice: {clean_msg}. Trying fallback...")

        raise RuntimeError(f"All Groq model attempts failed. Last error: {last_error}")

    def generate_vision(
        self,
        prompt: str,
        image_bytes: bytes,
        mime_type: str = "image/png",
        system_prompt: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 750,
    ) -> str:
        """
        Multimodal visual analysis for images, diagrams, charts, and technical figures.
        Extracts visual text and structural metadata to feed into grounded text generation.
        """
        # Extract image text and metadata via OCRProcessor.
        # Always remove the temporary file, including when OCR fails.
        from ingestion.ocr_processor import OCRProcessor
        ocr = OCRProcessor()
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                tmp.write(image_bytes)
                tmp_path = tmp.name
            img_text = ocr.extract_text(tmp_path)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.remove(tmp_path)

        multimodal_prompt = f"""[MULTIMODAL QUERY CONTEXT - ATTACHED IMAGE/DIAGRAM EVIDENCE]
The user provided an image or diagram along with their query.
Extracted Image Information:
{img_text}

USER INQUIRY:
{prompt}
"""
        return self.generate(
            prompt=multimodal_prompt,
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )

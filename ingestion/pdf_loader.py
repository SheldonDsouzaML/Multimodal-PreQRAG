# ingestion/pdf_loader.py

from __future__ import annotations

import io
import os
import tempfile
from typing import Any, Dict, List, Optional
import fitz
from PIL import Image


class PDFLoader:
    """
    Enterprise PDF Loader.
    - Page-by-page structured extraction preserving page numbers.
    - OCR fallback using OCRProcessor for scanned/rasterized PDF pages.
    - Scalable for large multi-page documents.
    """

    @staticmethod
    def extract_pages(pdf_path: str, ocr_processor=None) -> List[Dict[str, Any]]:
        pages_data = []
        source_name = os.path.basename(pdf_path)

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            print(f"[PDFLoader] Error opening PDF {pdf_path}: {e}")
            return [{
                "content": f"[Error reading PDF: {e}]",
                "source": source_name,
                "page": 1,
                "type": "pdf",
            }]

        total_pages = len(doc)
        has_any_text = False

        # First pass: Extract digital text directly from all pages
        for page_index in range(total_pages):
            page_num = page_index + 1
            try:
                page = doc[page_index]
                text = page.get_text("text").strip()
            except Exception as e:
                print(f"[PDFLoader] Error reading page {page_num}: {e}")
                text = ""

            if text:
                has_any_text = True
                pages_data.append({
                    "content": text,
                    "source": source_name,
                    "page": page_num,
                    "type": "pdf",
                })

        # Second pass: Only if PDF has zero digital text (scanned PDF) and OCR is available
        if not has_any_text and ocr_processor is not None:
            print(f"[PDFLoader] No digital text found in {source_name}. Attempting OCR fallback...")
            pages_data = []
            for page_index in range(min(total_pages, 20)):  # Guard max pages for OCR
                page_num = page_index + 1
                try:
                    page = doc[page_index]
                    pix = page.get_pixmap(dpi=150)
                    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
                        tmp_name = tmp.name
                    pix.save(tmp_name)
                    ocr_text = ocr_processor.extract_text(tmp_name)
                    if os.path.exists(tmp_name):
                        os.remove(tmp_name)
                    if ocr_text:
                        pages_data.append({
                            "content": ocr_text,
                            "source": source_name,
                            "page": page_num,
                            "type": "pdf",
                        })
                except Exception as e:
                    print(f"[PDFLoader] OCR failed on page {page_num}: {e}")

        doc.close()

        if not pages_data:
            pages_data.append({
                "content": f"[Empty PDF document: {source_name}]",
                "source": source_name,
                "page": 1,
                "type": "pdf",
            })

        return pages_data

    @staticmethod
    def extract_text(pdf_path: str, ocr_processor=None) -> Dict[str, Any]:
        """
        Extract text from PDF preserving structured page boundaries.
        """
        pages = PDFLoader.extract_pages(pdf_path, ocr_processor=ocr_processor)
        combined_text = "\n\n".join(
            f"--- PAGE {p['page']} ---\n{p['content']}" for p in pages if p.get("content")
        )
        return {
            "content": combined_text,
            "source": os.path.basename(pdf_path),
            "type": "pdf",
            "pages": pages,
        }
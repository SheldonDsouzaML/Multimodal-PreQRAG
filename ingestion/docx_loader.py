# ingestion/docx_loader.py

from __future__ import annotations

import os
from typing import Any, Dict, List
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph


class DOCXLoader:
    """
    Enterprise DOCX Loader.
    Extracts text preserving paragraph flow and converting DOCX tables into structured Markdown tables.
    """

    @staticmethod
    def _format_table_as_markdown(table: Table) -> str:
        rows_data = []
        for row in table.rows:
            row_cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            rows_data.append(row_cells)

        if not rows_data:
            return ""

        # Normalize column count
        max_cols = max(len(r) for r in rows_data)
        normalized_rows = [r + [""] * (max_cols - len(r)) for r in rows_data]

        header = normalized_rows[0]
        divider = ["---"] * max_cols
        md_lines = [
            "| " + " | ".join(header) + " |",
            "| " + " | ".join(divider) + " |",
        ]

        for r in normalized_rows[1:]:
            md_lines.append("| " + " | ".join(r) + " |")

        return "\n" + "\n".join(md_lines) + "\n"

    @staticmethod
    def extract_text(docx_path: str) -> Dict[str, Any]:
        document = Document(docx_path)
        source_name = os.path.basename(docx_path)

        content_parts = []

        # Iterate over all document elements (paragraphs and tables in order)
        for element in document.element.body:
            if element.tag.endswith("p"):
                para = Paragraph(element, document)
                text = para.text.strip()
                if text:
                    content_parts.append(text)
            elif element.tag.endswith("tbl"):
                tbl = Table(element, document)
                tbl_md = DOCXLoader._format_table_as_markdown(tbl)
                if tbl_md.strip():
                    content_parts.append(tbl_md)

        full_text = "\n\n".join(content_parts)

        return {
            "content": full_text,
            "source": source_name,
            "type": "docx",
            "pages": [{
                "content": full_text,
                "source": source_name,
                "page": 1,
                "type": "docx",
            }],
        }
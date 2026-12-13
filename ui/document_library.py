# ui/document_library.py

from __future__ import annotations

import os
import tempfile
from pathlib import Path
import streamlit as st

from ui.utils import (
    clean_display_filename,
    documents_by_source,
    escape,
    load_vector_metadata,
    truncate_text,
)

SUPPORTED_TYPES = [
    "pdf",
    "docx",
    "png",
    "jpg",
    "jpeg",
    "webp",
    "txt",
    "md",
    "csv",
    "json",
    "yaml",
    "yml",
    "py",
    "log",
]


def write_uploads(uploaded_files, temp_dir: str):
    files = []
    directory = Path(temp_dir)

    for file_number, uploaded in enumerate(uploaded_files, start=1):
        filename = uploaded.name.replace(chr(92), "/").split("/")[-1] or "upload.bin"
        target = directory / f"{file_number}_{filename}"
        target.write_bytes(uploaded.getbuffer())

        files.append({
            "path": str(target),
            "original_name": filename,
        })

    return files


def render_document_card(record: dict):
    doc_type = str(record.get("type", "file")).lower()
    raw_source = record.get("source", "Unknown document")
    display_source = clean_display_filename(raw_source, max_len=45)
    chunks = int(record.get("chunks", 0) or 0)
    words = int(record.get("words", 0) or 0)
    preview = escape(truncate_text(record.get("preview", ""), 260))

    type_class = "text"
    if "pdf" in doc_type:
        type_class = "pdf"
    elif "docx" in doc_type:
        type_class = "docx"
    elif any(img in doc_type for img in ["image", "png", "jpg", "jpeg", "webp"]):
        type_class = "image"

    card_html = (
        f'<div class="doc-card">'
        f'<div style="display: flex; align-items: flex-start; justify-content: space-between; gap: 12px; margin-bottom: 8px;">'
        f'<div style="display: flex; align-items: center; gap: 10px;">'
        f'<span class="doc-type-badge {type_class}">{doc_type.upper()}</span>'
        f'<span style="font-weight: 800; font-size: 14px; color: var(--text-primary);" title="{escape(raw_source)}">{escape(display_source)}</span>'
        f'</div>'
        f'<div style="font-size: 11px; color: var(--text-muted); font-family: ui-monospace, monospace;">'
        f'{chunks} chunk{"s" if chunks != 1 else ""} · {words:,} words'
        f'</div>'
        f'</div>'
        f'<div style="font-size: 12px; color: var(--text-secondary); line-height: 1.55; background: rgba(255,255,255,0.015); padding: 10px 12px; border-radius: 8px; border: 1px solid var(--panel-border);">'
        f'{preview or "No content preview available."}'
        f'</div>'
        f'</div>'
    )
    st.html(card_html)


def render_document_library(
    get_indexing_service,
    refresh_knowledge_base,
):
    metadata = load_vector_metadata()
    records = documents_by_source(metadata)
    doc_count = len(records)
    chunk_count = len(metadata)

    # Heading
    st.markdown(
        """
        <div style="margin-bottom: 20px;">
            <div class="hero-tag">📂 PREQRAG MULTIMODAL KNOWLEDGE BASE</div>
            <h2 style="margin: 6px 0; font-size: 26px; font-weight: 850;">Document Library & Ingestion</h2>
            <p style="color: var(--text-muted); font-size: 13px; margin: 0;">
                Upload PDFs, DOCX, text files, and images. PreQRAG extracts text, chunks at semantic boundaries, and indexes into the FAISS and BM25 dual-retrieval store.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Telemetry Bar
    status_text = "● Knowledge Base Ready" if metadata else "○ Knowledge Base Empty"
    status_class = "ready" if metadata else ""
    # Do not download/load embedding weights just to render the document page.
    accel_tag = "⚡ Automatic GPU / CPU acceleration"

    st.markdown(
        f"""
        <div style="display: flex; align-items: center; gap: 10px; margin-bottom: 24px; flex-wrap: wrap;">
            <div class="telemetry-pill {status_class}">
                <span class="telemetry-dot {'empty' if not metadata else ''}"></span>
                {status_text}
            </div>
            <div class="telemetry-pill">
                <strong>{doc_count}</strong> Documents Indexed
            </div>
            <div class="telemetry-pill">
                <strong>{chunk_count:,}</strong> Active Chunks
            </div>
            <div class="telemetry-pill" style="color: var(--cyan-primary); border-color: rgba(6, 182, 212, 0.35); background: rgba(6, 182, 212, 0.08);">
                {accel_tag}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Ingestion Controls
    upload_col, demo_col = st.columns([2, 1], gap="medium")

    with upload_col:
        st.markdown("### 📤 Upload New Documents")
        uploaded_files = st.file_uploader(
            "Select files from your computer",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            help="Supported formats: PDF, DOCX, PNG, JPG, JPEG, WEBP, TXT, MD, CSV, JSON, LOG, PY",
        )

        if uploaded_files:
            st.caption(f"📁 {len(uploaded_files)} file(s) ready for indexing.")
            btn_col1, btn_col2 = st.columns([2, 1])

            with btn_col1:
                index_btn = st.button(
                    "⚡ Index Uploaded Files",
                    type="primary",
                    use_container_width=True,
                    key="doclib-index-btn",
                )
            with btn_col2:
                replace_existing = st.checkbox("Replace existing index", value=False, key="doclib-replace-chk")

            if index_btn:
                progress_bar = st.progress(0, text="Preparing document ingestion...")
                def _doclib_cb(pct: int, msg: str):
                    progress_bar.progress(min(pct, 100), text=msg)

                try:
                    with tempfile.TemporaryDirectory() as temp_dir:
                        file_infos = write_uploads(uploaded_files, temp_dir)
                        result = get_indexing_service().index_documents(
                            file_infos,
                            replace=replace_existing,
                            progress_callback=_doclib_cb,
                        )

                    refresh_knowledge_base()
                    progress_bar.empty()
                    st.success(f"Successfully indexed {result['documents']} document(s) into {result['chunks']} chunks! Total: {result.get('total_chunks', result['chunks']):,}")
                    st.rerun()

                except Exception as exc:
                    progress_bar.empty()
                    st.error(f"Indexing error: {exc}")

    with demo_col:
        st.markdown(
            """
            <div style="background: var(--panel); border: 1px solid var(--panel-border); border-radius: 14px; padding: 18px;">
                <div style="font-size: 13px; font-weight: 800; color: var(--text-primary); margin-bottom: 6px;">
                    📚 Instant Demo Knowledge Base
                </div>
                <div style="font-size: 11px; color: var(--text-muted); line-height: 1.5; margin-bottom: 14px;">
                    Don't have files right now? Load 3 pre-configured technical specifications, cloud security audits, and research reports with 1 click.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if st.button("🚀 Load Demo Documents", use_container_width=True, key="doclib-demo-btn"):
            p_bar = st.progress(0, text="Loading demo documents...")
            def _demo_cb(pct: int, msg: str):
                p_bar.progress(min(pct, 100), text=msg)

            try:
                res = get_indexing_service().load_demo_documents(progress_callback=_demo_cb)
                refresh_knowledge_base()
                p_bar.empty()
                st.success(f"Loaded {res['documents']} demo documents ({res['chunks']} chunks)!")
                st.rerun()
            except Exception as e:
                p_bar.empty()
                st.error(f"Failed to load demo documents: {e}")

    # Maintenance Section
    if records:
        st.markdown("---")
        maint_col1, maint_col2 = st.columns([3, 1], vertical_alignment="center")
        with maint_col1:
            st.markdown(f"### 📑 Active Indexed Documents ({len(records)})")
        with maint_col2:
            if st.button("🗑️ Clear Knowledge Base", key="doclib-clear-btn", use_container_width=True):
                try:
                    get_indexing_service().clear_index()
                    refresh_knowledge_base()
                    st.success("Knowledge base cleared.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Clear failed: {e}")

        for record in records:
            render_document_card(record)
    else:
        st.markdown(
            """
            <div style="text-align: center; padding: 48px 20px; background: var(--panel); border: 1px dashed var(--panel-border); border-radius: 14px; margin-top: 20px;">
                <div style="font-size: 32px; margin-bottom: 8px;">📭</div>
                <div style="font-size: 15px; font-weight: 700; color: var(--text-primary);">No documents indexed yet</div>
                <div style="font-size: 12px; color: var(--text-muted); margin-top: 4px; max-width: 440px; margin-left: auto; margin-right: auto;">
                    Upload a PDF, DOCX, text file, or image above, or click "Load Demo Documents" to begin asking questions.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
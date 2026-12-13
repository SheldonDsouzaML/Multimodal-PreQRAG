from __future__ import annotations

import streamlit as st

from ui.utils import corpus_stats, escape, load_vector_metadata


VIEW_COPY = {
    "Ask": "Grounded answers from the indexed document collection.",
    "Documents": "Ingest PDFs, Word documents, and OCR-readable images.",
    "Retrieval": "Inspect query planning, citations, and ranked evidence.",
    "Analytics": "Review corpus coverage and indexed content mix.",
    "Settings": "Tune interface preferences and refresh cached services.",
}


def render_hero(active_view: str):
    stats = corpus_stats(load_vector_metadata())
    status = "Index ready" if stats["index_ready"] else "Index pending"
    status_class = "" if stats["index_ready"] else "warn"

    st.markdown(
        f"""
        <div class="hero-shell">
            <div class="hero-grid">
                <div>
                    <div class="hero-kicker">PreQRAG Studio / {escape(active_view)}</div>
                    <h1 class="hero-title">Multimodal document intelligence</h1>
                    <div class="hero-copy">{escape(VIEW_COPY.get(active_view, VIEW_COPY["Ask"]))}</div>
                    <div class="hero-actions">
                        <span class="chip chip-strong">{escape(status)}</span>
                        <span class="chip">{stats["chunks"]} chunks</span>
                        <span class="chip">{stats["words"]:,} words</span>
                    </div>
                </div>
                <div class="hero-telemetry">
                    <div class="mini-card"><strong>{stats["documents"]}</strong><span>Documents</span></div>
                    <div class="mini-card"><strong>{stats["chunks"]}</strong><span>Chunks</span></div>
                    <div class="mini-card"><strong>{stats["words"]:,}</strong><span>Indexed words</span></div>
                    <div class="mini-card"><strong><span class="status-dot {status_class}"></span></strong><span>{escape(status)}</span></div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

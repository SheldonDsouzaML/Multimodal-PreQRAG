# app.py

import sys
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import tempfile
from pathlib import Path
import streamlit as st

from ui.state import clear_chat, init_session_state
from ui.styles import apply_global_styles
from ui.utils import (
    clean_display_filename,
    clear_vector_metadata_cache,
    corpus_stats,
    documents_by_source,
    load_vector_metadata,
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="PreQRAG Studio",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# SERVICES
# ============================================================

@st.cache_resource(show_spinner=False)
def get_rag_service():
    from services.rag_service import RAGService
    return RAGService()


@st.cache_resource(show_spinner=False)
def get_indexing_service():
    from services.indexing_service import IndexingService
    return IndexingService()


def refresh_knowledge_base():
    try:
        get_rag_service().reload_index()
    except Exception as e:
        print(f"[app] Notice reloading index: {e}")
    clear_vector_metadata_cache()


# ============================================================
# SIDEBAR
# ============================================================

def render_sidebar():
    metadata = load_vector_metadata()
    stats = corpus_stats(metadata)
    records = documents_by_source(metadata)

    with st.sidebar:
        # Brand Header
        st.markdown(
            """
            <div class="sidebar-brand">
                <div class="sidebar-logo">P</div>
                <div>
                    <div class="sidebar-title">PreQRAG Studio</div>
                    <div class="sidebar-subtitle">DOCUMENT INTELLIGENCE · SIGIR '25</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Telemetry Status
        is_ready = stats["index_ready"]
        status_label = "Knowledge Base Active" if is_ready else "Knowledge Base Empty"
        status_class = "ready" if is_ready else ""

        st.markdown(
            f"""
            <div class="telemetry-pill {status_class}" style="width: 100%; justify-content: center; margin-bottom: 16px;">
                <span class="telemetry-dot {'empty' if not is_ready else ''}"></span>
                {status_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Hardware Acceleration Badge
        device_info = get_indexing_service().embedder.get_device_info()
        accel_label = f"⚡ GPU: {device_info['device_name']}" if device_info.get("is_cuda") else "⚡ Multi-Core CPU Accelerated"
        st.markdown(
            f"""
            <div style="font-size: 11px; font-weight: 700; color: var(--cyan-primary); background: rgba(6, 182, 212, 0.1); border: 1px solid rgba(6, 182, 212, 0.25); border-radius: 8px; padding: 6px 10px; text-align: center; margin-bottom: 14px;">
                {accel_label}
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Quick Ingest Box
        st.markdown('<div class="sidebar-section-title">⚡ Quick Document Ingestion</div>', unsafe_allow_html=True)

        sidebar_uploads = st.file_uploader(
            "Upload files",
            type=["pdf", "docx", "txt", "md", "csv", "json", "png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="sidebar-file-uploader",
            label_visibility="collapsed",
        )

        if sidebar_uploads:
            st.caption(f"📁 {len(sidebar_uploads)} file(s) chosen.")
            if st.button("⚡ Index Selected Files", type="primary", use_container_width=True, key="sidebar-index-btn"):
                p_bar = st.progress(0, text="Preparing document ingestion...")
                def _sidebar_cb(pct: int, msg: str):
                    p_bar.progress(min(pct, 100), text=msg)

                try:
                    from ui.document_library import write_uploads
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        file_infos = write_uploads(sidebar_uploads, tmp_dir)
                        res = get_indexing_service().index_documents(
                            file_infos,
                            replace=False,
                            progress_callback=_sidebar_cb,
                        )
                    refresh_knowledge_base()
                    p_bar.empty()
                    st.success(f"Indexed {res['documents']} file(s) into {res['chunks']} chunks! Total: {res.get('total_chunks', res['chunks']):,}")
                    st.rerun()
                except Exception as e:
                    p_bar.empty()
                    st.error(f"Upload error: {e}")

        # Load Demo Documents Button
        if st.button("📚 Load Demo Documents", use_container_width=True, key="sidebar-demo-btn"):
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

        # Corpus Telemetry
        st.markdown('<div class="sidebar-section-title">📊 Knowledge Base Stats</div>', unsafe_allow_html=True)

        m_col1, m_col2 = st.columns(2)
        with m_col1:
            st.metric("Documents", stats["documents"])
            st.metric("Words", f"{stats['words']:,}")
        with m_col2:
            st.metric("Chunks", stats["chunks"])
            st.metric("Embedding", "768d")

        # Active Documents List
        if records:
            st.markdown('<div class="sidebar-section-title">📑 Active Documents</div>', unsafe_allow_html=True)
            for r in records[:6]:
                src = r.get("source", "Doc")
                chk = r.get("chunks", 0)
                display_name = clean_display_filename(src, max_len=26)
                st.caption(f"• **{display_name}** ({chk} chunks)", help=src)
            if len(records) > 6:
                st.caption(f"*(and {len(records) - 6} more...)*")

        # Settings
        st.markdown('<div class="sidebar-section-title">⚙️ Settings & Model</div>', unsafe_allow_html=True)

        from llm.groq_client import GroqClient
        available_models = GroqClient.get_supported_models()

        current_model = st.session_state.get("selected_model", available_models[0])
        model_idx = available_models.index(current_model) if current_model in available_models else 0

        selected_model = st.selectbox(
            "Groq Model",
            available_models,
            index=model_idx,
            key="sidebar-model-select",
        )
        st.session_state.selected_model = selected_model

        st.session_state.show_trace = st.checkbox(
            "Show 5-Stage Pipeline Trace",
            value=st.session_state.get("show_trace", True),
            key="sidebar-trace-chk",
        )

        st.markdown("---")

        # Actions
        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button("🔄 Clear Chat", use_container_width=True, key="sidebar-clearchat-btn"):
                clear_chat()
                st.rerun()
        with btn_c2:
            if st.button("🗑️ Clear KB", use_container_width=True, key="sidebar-clearkb-btn"):
                try:
                    get_indexing_service().clear_index()
                    refresh_knowledge_base()
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {e}")


# ============================================================
# TOP NAVIGATION BAR
# ============================================================

def render_topbar():
    current_page = st.session_state.get("preqrag_page", "Ask")

    metadata = load_vector_metadata()
    stats = corpus_stats(metadata)

    nav_col, spacer, stat_col = st.columns([5, 2, 4], vertical_alignment="center")

    with nav_col:
        c1, c2, c3 = st.columns(3)
        with c1:
            if st.button(
                "💬 Research & Chat",
                key="nav-ask",
                use_container_width=True,
                type="primary" if current_page == "Ask" else "secondary",
            ):
                st.session_state.preqrag_page = "Ask"
                st.rerun()
        with c2:
            if st.button(
                "📁 Document Library",
                key="nav-docs",
                use_container_width=True,
                type="primary" if current_page == "Documents" else "secondary",
            ):
                st.session_state.preqrag_page = "Documents"
                st.rerun()
        with c3:
            if st.button(
                "⚡ Retrieval Telemetry",
                key="nav-inspector",
                use_container_width=True,
                type="primary" if current_page == "Inspector" else "secondary",
            ):
                st.session_state.preqrag_page = "Inspector"
                st.rerun()

    with stat_col:
        is_ready = stats["index_ready"]
        status_color = "var(--emerald)" if is_ready else "var(--amber)"
        status_text = f"{stats['documents']} docs · {stats['chunks']:,} chunks" if is_ready else "0 documents (Index empty)"
        st.markdown(
            f"""
            <div style="text-align: right; font-size: 11.5px; color: var(--text-muted); font-family: ui-monospace, monospace;">
                <span style="display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: {status_color}; margin-right: 6px; vertical-align: middle;"></span>
                {status_text}
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height: 1px; background: var(--border); margin-top: 12px; margin-bottom: 20px;"></div>', unsafe_allow_html=True)


# ============================================================
# MAIN
# ============================================================

def main():
    init_session_state()
    apply_global_styles()

    render_sidebar()
    render_topbar()

    page = st.session_state.get("preqrag_page", "Ask")

    if page == "Documents":
        from ui.document_library import render_document_library
        render_document_library(get_indexing_service, refresh_knowledge_base)
    elif page == "Inspector":
        from ui.inspector import render_inspector
        render_inspector()
    else:
        from ui.chat_interface import render_chat_interface
        render_chat_interface(get_rag_service)


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
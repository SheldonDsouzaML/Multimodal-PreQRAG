# ui/inspector.py

from __future__ import annotations

import streamlit as st

from preqrag.classifier import QuestionClassifier
from preqrag.rewriter import QuestionRewriter
from ui.utils import corpus_stats, load_vector_metadata


def render_inspector():
    st.markdown(
        """
        <div style="margin-bottom: 24px;">
            <div class="hero-tag">🔬 PREQRAG ARCHITECTURE & VECTOR INSPECTOR</div>
            <h2 style="margin: 6px 0; font-size: 26px; font-weight: 850;">Pipeline Telemetry & Query Decomposer</h2>
            <p style="color: var(--text-muted); font-size: 13px; margin: 0;">
                Inspect live FAISS dense embeddings, BM25 inverted index, and test the PreQRAG 5-stage query decomposition engine.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    metadata = load_vector_metadata()
    stats = corpus_stats(metadata)

    # Telemetry metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Indexed Chunks", f"{stats['chunks']:,}")
    with col2:
        st.metric("Unique Documents", f"{stats['documents']:,}")
    with col3:
        st.metric("Indexed Words", f"{stats['words']:,}")
    with col4:
        st.metric("Embedding Dimension", "768 (BGE-Base)")

    st.markdown("---")

    # Interactive Query Planner Tester
    st.markdown("### ⚡ Live Query Classification & Decomposition Tester")
    st.caption("Test how PreQRAG classifies and rewrites queries in real-time using the ML LinearSVC model and paper rules.")

    sample_queries = [
        "What is the maximum continuous operating torque of pump A-12?",
        "Compare the security compliance of the cloud system with the inspection protocol of the pump",
        "Why does pump A-12 require preventative maintenance every 500 hours?",
    ]

    selected_sample = st.selectbox(
        "Select a sample query to test or type your own below:",
        ["(Custom Query)"] + sample_queries,
    )

    default_test = "" if selected_sample == "(Custom Query)" else selected_sample
    test_input = st.text_input(
        "Enter test query:",
        value=default_test,
        placeholder="e.g. Compare the specifications of pump A-12 and the firewall standards",
    )

    if test_input.strip():
        with st.spinner("Analyzing query through PreQRAG classifier & rewriter..."):
            classification = QuestionClassifier.classify(test_input)
            is_multi = classification["is_multi_doc"]
            rewrites = QuestionRewriter.rewrite(test_input, is_multi_doc=is_multi)

        res_col1, res_col2 = st.columns([1, 1], gap="medium")

        with res_col1:
            st.markdown("#### 🏷️ Stage 1: Question Classification")
            q_type = classification["question_type"].upper()
            badge_color = "#8b5cf6" if is_multi else "#06b6d4"

            st.markdown(
                f"""
                <div style="background: rgba(255,255,255,0.02); border: 1px solid var(--panel-border); border-radius: 12px; padding: 16px;">
                    <div style="font-size: 11px; font-weight: 700; color: var(--text-muted); margin-bottom: 6px;">CLASSIFIED TYPE</div>
                    <div style="display: inline-block; font-size: 13px; font-weight: 800; color: {badge_color}; background: rgba(255,255,255,0.05); padding: 4px 10px; border-radius: 6px; border: 1px solid {badge_color}; margin-bottom: 12px;">
                        {q_type}
                    </div>
                    <div style="font-size: 12px; color: var(--text-secondary); line-height: 1.6;">
                        <strong>ML Model Prediction:</strong> {classification.get('ml_prediction', 'N/A')}<br>
                        <strong>Confidence:</strong> {float(classification.get('ml_confidence', 0.0)):.2%}<br>
                        <strong>Rule Signals:</strong> {', '.join(classification.get('rule_signals', [])) or 'None (Single Aspect)'}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with res_col2:
            st.markdown("#### 🔄 Stage 2: Query Rewriting / Decomposition")
            if is_multi:
                sub_qs = rewrites.get("sub_questions", [])
                st.markdown(f"Decomposed into **{len(sub_qs)} independent sub-questions**:")
                for idx, sq in enumerate(sub_qs, 1):
                    st.code(f"Sub-question {idx}: {sq}", language=None)
            else:
                st.caption("Dual-View Query Formulation:")
                st.markdown("**Dense-Optimized Core (FAISS Vector Embedding):**")
                st.code(rewrites.get("dense_rewrite", test_input), language=None)
                st.markdown("**Sparse-Optimized Keywords (BM25 Lexical Index):**")
                st.code(rewrites.get("sparse_rewrite", test_input), language=None)

    st.markdown("---")

    # Vectorstore Chunks Preview
    st.markdown("### 📦 Active Index Chunks Explorer")
    if metadata:
        st.caption(f"Displaying {min(len(metadata), 10)} of {len(metadata)} indexed passages.")
        for idx, chunk in enumerate(metadata[:10]):
            with st.expander(f"Chunk [{chunk.get('chunk_id', idx)}] · {chunk.get('source', 'Unknown')} (p.{chunk.get('page', 1)})", expanded=False):
                st.text(chunk.get("content", ""))
    else:
        st.info("No chunks currently indexed. Upload files or click 'Load Demo Documents' in the sidebar.")

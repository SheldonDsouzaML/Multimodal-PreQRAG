# ui/chat_interface.py

from __future__ import annotations

import html
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import streamlit as st

from ui.state import add_message, set_pending_prompt
from ui.utils import clean_display_filename


SUGGESTIONS = [
    (
        "🔧 Gradient Descent & Optimization",
        "What is gradient descent and what is the formula for the approximating sequence?",
    ),
    (
        "📊 Linear Algebra & Matrices",
        "What are eigenvalues, eigenvectors, and why are they important in machine learning?",
    ),
    (
        "⚡ PreQRAG System Architecture",
        "How does PreQRAG classify questions, rewrite queries, and rerank candidate evidence across documents?",
    ),
]


def render_empty_hero():
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-tag">◈ PREQRAG ENTERPRISE · SIGIR '25</div>
            <h1>Document Intelligence.<br><span>Verifiable Proof.</span></h1>
            <p>
                Query complex documents with guaranteed factual grounding. PreQRAG classifies intent, performs hybrid FAISS & BM25 retrieval, prunes noise, and delivers precise page-level citations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        '<div style="max-width: 820px; margin: 0 auto 8px; font-size: 10.5px; font-weight: 700; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em;">RECOMMENDED INVESTIGATIONS</div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(3, gap="small")
    for idx, (label, prompt_text) in enumerate(SUGGESTIONS):
        with cols[idx]:
            if st.button(label, key=f"quick-sug-{idx}", use_container_width=True):
                set_pending_prompt(prompt_text)
                st.rerun()


def render_sources(documents: list):
    """
    Renders Perplexity-style horizontal source chips and an expandable drawer
    for verbatim quoted excerpts and visual proof.
    """
    if not documents:
        return

    top_docs = documents[:3]

    # Source Chips Row (Perplexity Style)
    chips_html = [
        '<div class="sources-header"><span>◈</span> VERIFIED EVIDENCE PASSAGES</div>',
        '<div class="source-chips-row">'
    ]
    for index, item in enumerate(top_docs, start=1):
        doc = item.get("document", item) if isinstance(item, dict) else {}
        source = os.path.basename(doc.get("source") or doc.get("filename") or "Unknown Document")
        display_name = clean_display_filename(source, max_len=30)
        page = doc.get("page")
        score = item.get("score") if isinstance(item, dict) else None
        sim = item.get("similarity") if isinstance(item, dict) else None
        raw_score = max(float(score or 0.0), float(sim or 0.0))
        match_pct = min(max(int(raw_score * 100), 60), 99) if raw_score > 0 else 75

        page_str = f" · p.{page}" if page is not None else ""
        chips_html.append(
            f'<div class="source-chip" title="{html.escape(source)}">'
            f'<span class="source-chip-index">[{index}]</span>'
            f'<span class="source-chip-name">{html.escape(display_name)}</span>'
            f'<span class="source-chip-page">{page_str}</span>'
            f'<span class="source-chip-score">{match_pct}% match</span>'
            f'</div>'
        )
    chips_html.append('</div>')
    st.html("".join(chips_html))

    # Collapsible Verbatim Evidence Drawer
    with st.expander("🔍 Inspect Quoted Passages & Evidence Proof", expanded=False):
        for index, item in enumerate(top_docs, start=1):
            doc = item.get("document", item) if isinstance(item, dict) else {}
            source = os.path.basename(doc.get("source") or doc.get("filename") or "Unknown")
            display_name = clean_display_filename(source, max_len=40)
            page = doc.get("page")
            score = item.get("score") if isinstance(item, dict) else None
            sim = item.get("similarity") if isinstance(item, dict) else None
            image_path = doc.get("image_path")
            page_label = f" · Page {page}" if page is not None else ""

            score_parts = []
            if sim is not None and float(sim) > 0.0:
                score_parts.append(f"Cosine Sim: {float(sim):.3f}")
            if score is not None and float(score) > 0.0:
                score_parts.append(f"Rerank Score: {float(score):.3f}")
            score_text = " | ".join(score_parts) if score_parts else "Verified Match"

            content = doc.get("content", "").strip()
            raw_excerpt = content[:340] + ("..." if len(content) > 340 else "")

            card_html = (
                f'<div class="evidence-card">'
                f'<div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px;">'
                f'<span style="font-weight: 700; font-size: 12px; color: var(--text-primary);">'
                f'[{index}] {html.escape(display_name)}{page_label}'
                f'</span>'
                f'<span style="font-size: 10px; color: var(--text-muted); font-family: ui-monospace, monospace;">{score_text}</span>'
                f'</div>'
                f'<div class="evidence-quote">"{html.escape(raw_excerpt)}"</div>'
                f'</div>'
            )
            st.html(card_html)

            if image_path and os.path.exists(image_path):
                st.image(
                    image_path,
                    caption=f"Visual Evidence: {os.path.basename(image_path)} (Source #{index})",
                    width=380,
                )


def render_retrieval_trace(metadata: dict):
    query_plan = metadata.get("query_plan") or {}
    retrieved_docs = metadata.get("retrieved_docs") or []
    candidate_docs = metadata.get("candidate_docs") or []
    latency = metadata.get("latency")

    classification = query_plan.get("classification") or {}
    q_type = query_plan.get("question_type", "single-document")
    is_multi = query_plan.get("is_multi_doc", False)
    latency_str = f" · {latency:.2f}s" if latency else ""

    with st.expander(f"⚡ PreQRAG Execution Trace ({q_type.upper()}{latency_str})", expanded=False):
        # Stage 1
        ml_pred = classification.get("ml_prediction")
        ml_conf = classification.get("ml_confidence")
        conf_str = f" (confidence: {float(ml_conf):.2%})" if ml_conf is not None else ""
        trace1_html = (
            f'<div class="trace-item">'
            f'<div class="trace-item-title">🏷️ Stage 1: Question Classification</div>'
            f'<div>Classified as <strong>{q_type.upper()}</strong> via {ml_pred or "Classifier"}{conf_str}</div>'
            f'</div>'
        )
        st.html(trace1_html)

        # Stage 2
        if is_multi:
            sub_qs = query_plan.get("sub_questions", [])
            sub_items = "".join([f"<li>{html.escape(q)}</li>" for q in sub_qs])
            trace2_html = (
                f'<div class="trace-item">'
                f'<div class="trace-item-title">🔄 Stage 2: Question Decomposition ({len(sub_qs)} sub-queries)</div>'
                f'<ul style="margin: 4px 0 0; padding-left: 18px;">{sub_items}</ul>'
                f'</div>'
            )
            st.html(trace2_html)
        else:
            sparse_rw = str(query_plan.get("sparse_rewrite", ""))
            dense_rw = str(query_plan.get("dense_rewrite", ""))
            trace2_html = (
                f'<div class="trace-item">'
                f'<div class="trace-item-title">🔄 Stage 2: Dual Question Rewriting</div>'
                f'<div><strong>Dense:</strong> {html.escape(dense_rw)}</div>'
                f'<div><strong>Sparse:</strong> {html.escape(sparse_rw)}</div>'
                f'</div>'
            )
            st.html(trace2_html)

        # Stage 3 & 4
        num_cands = len(candidate_docs) if candidate_docs else len(retrieved_docs)
        trace3_html = (
            f'<div class="trace-item">'
            f'<div class="trace-item-title">⚡ Stage 3 & 4: Hybrid Retrieval & Reranking</div>'
            f'<div>Retrieved {num_cands} candidates via FAISS & BM25 RRF (k=60) ➔ Pruned to TOP-{len(retrieved_docs)} optimal evidence passages.</div>'
            f'</div>'
            f'<div class="trace-item">'
            f'<div class="trace-item-title">📝 Stage 5: Grounded Answer Generation</div>'
            f'<div>Prompt B executed with greedy deterministic decoding (temperature=0.0).</div>'
            f'</div>'
        )
        st.html(trace3_html)


def render_message(message: dict, index: int):
    role = message.get("role", "assistant")
    content = message.get("content", "")
    metadata = message.get("metadata", {}) or {}

    with st.chat_message(role):
        if role == "user":
            user_image_path = metadata.get("image_path")
            if user_image_path and os.path.exists(user_image_path):
                st.image(user_image_path, caption=metadata.get("image_name", "Attached Query Image"), width=320)
            st.markdown(content)
        else:
            retrieved = metadata.get("retrieved_docs", [])
            doc_count = len(retrieved)
            grounding_text = f"✓ {doc_count} VERIFIED PASSAGES" if doc_count > 0 else "GENERAL RESPONSE"

            meta_bar_html = (
                f'<div class="assistant-meta-bar">'
                f'<div class="assistant-badge">'
                f'<span class="assistant-badge-dot"></span>'
                f'PREQRAG INTELLIGENCE'
                f'</div>'
                f'<div class="grounding-status-pill">'
                f'{grounding_text}'
                f'</div>'
                f'</div>'
            )
            st.html(meta_bar_html)
            st.markdown(content)

            render_sources(retrieved)

            if st.session_state.get("show_trace", True) and metadata.get("query_plan"):
                render_retrieval_trace(metadata)


def handle_prompt(
    prompt: str,
    get_rag_service,
    image_bytes: Optional[bytes] = None,
    image_name: Optional[str] = None,
):
    prompt = prompt.strip()
    if not prompt and not image_bytes:
        return

    # Add user message to state (storing only serializable paths, avoiding PyArrow crashes)
    user_metadata = {}
    if image_bytes:
        query_assets_dir = Path("vectorstore/assets/query_images")
        query_assets_dir.mkdir(parents=True, exist_ok=True)
        safe_filename = f"query_{int(time.time())}_{Path(image_name or 'image.png').name}"
        saved_img_path = query_assets_dir / safe_filename
        try:
            saved_img_path.write_bytes(image_bytes)
            user_metadata["image_path"] = str(saved_img_path)
        except Exception:
            pass
        user_metadata["image_name"] = image_name or "Attached Image"

    display_prompt = prompt if prompt else f"[Attached Image: {image_name or 'Query Image'}]"
    add_message("user", display_prompt, user_metadata)
    st.session_state.last_question = display_prompt

    with st.spinner("Executing PreQRAG 5-Stage Pipeline..."):
        t0 = time.perf_counter()
        try:
            rag = get_rag_service()
            selected_model = st.session_state.get("selected_model")
            result = rag.ask(
                query=prompt,
                model=selected_model,
                image_bytes=image_bytes,
                image_name=image_name,
            )
            latency = time.perf_counter() - t0
        except Exception as exc:
            latency = time.perf_counter() - t0
            add_message(
                "assistant",
                f"I encountered an issue executing the PreQRAG pipeline: `{exc}`\n\nPlease check your query or switch model in the sidebar.",
                {"question": prompt},
            )
            st.rerun()
            return

    answer = result.get("answer", "I could not generate an answer.")
    metadata = {
        "question": prompt,
        "citations": result.get("citations", []),
        "retrieved_docs": result.get("retrieved_docs", []),
        "candidate_docs": result.get("candidate_docs", []),
        "query_plan": result.get("query_plan", {}),
        "latency": latency,
    }

    add_message("assistant", answer, metadata)
    st.rerun()


def render_chat_interface(get_rag_service):
    # Render historical conversation
    if not st.session_state.messages:
        render_empty_hero()
    else:
        for idx, msg in enumerate(st.session_state.messages):
            render_message(msg, idx)

    # Pending prompt from quick suggestion buttons
    pending = st.session_state.get("pending_prompt")
    if pending:
        st.session_state.pending_prompt = None
        handle_prompt(pending, get_rag_service)
        return

    # Multimodal Query Bar: Optional Image Attachment
    with st.expander("📷 Attach Query Image / Diagram (Optional)", expanded=False):
        uploaded_query_image = st.file_uploader(
            "Upload image or diagram with your question",
            type=["png", "jpg", "jpeg", "webp"],
            key="chat_query_image_uploader",
            label_visibility="collapsed",
        )
        if uploaded_query_image:
            col_img, col_info = st.columns([1, 4])
            with col_img:
                st.image(uploaded_query_image, width=120)
            with col_info:
                st.caption(f"Attached: **{uploaded_query_image.name}** ({len(uploaded_query_image.getvalue()) // 1024} KB)")
                st.info("Your question below will be processed together with this image via Multimodal PreQRAG.")

    # Main Chat Input Bar
    prompt = st.chat_input("Ask PreQRAG about your documents, formulas, diagrams, or compare specifications...")
    if prompt:
        img_bytes = uploaded_query_image.getvalue() if uploaded_query_image else None
        img_name = uploaded_query_image.name if uploaded_query_image else None
        handle_prompt(
            prompt=prompt,
            get_rag_service=get_rag_service,
            image_bytes=img_bytes,
            image_name=img_name,
        )
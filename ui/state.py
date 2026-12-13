from __future__ import annotations

import streamlit as st


# ============================================================
# INITIAL STATE
# ============================================================

def init_session_state():

    defaults = {
        "preqrag_page": "Ask",
        "messages": [],
        "pending_prompt": None,
        "last_question": None,
        "last_result": None,
        "service_latency": None,
        "selected_model": "openai/gpt-oss-120b",
        "show_trace": True,
        "top_k_rerank": 3,
    }

    for key, value in defaults.items():

        if key not in st.session_state:

            if isinstance(value, list):
                st.session_state[key] = []

            elif isinstance(value, dict):
                st.session_state[key] = {}

            else:
                st.session_state[key] = value


# ============================================================
# MESSAGES
# ============================================================

def add_message(
    role: str,
    content: str,
    metadata: dict | None = None,
) -> dict:

    message = {
        "role": role,
        "content": content,
        "metadata": metadata or {},
    }

    st.session_state.messages.append(message)

    return message


# ============================================================
# CLEAR CHAT
# ============================================================

def clear_chat():

    st.session_state.messages = []

    st.session_state.pending_prompt = None

    st.session_state.last_question = None

    st.session_state.last_result = None

    st.session_state.service_latency = None


# ============================================================
# QUICK PROMPT
# ============================================================

def set_pending_prompt(prompt: str):

    st.session_state.pending_prompt = prompt
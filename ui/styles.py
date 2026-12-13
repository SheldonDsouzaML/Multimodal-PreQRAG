from __future__ import annotations

import streamlit as st


CSS = r"""
/* ============================================================
   PREQRAG STUDIO · ENTERPRISE DESIGN SYSTEM (MINIMAL GRAPHITE)
   ============================================================ */

:root {
    --bg: #090b0e;
    --surface: #11141a;
    --surface-card: #151921;
    --surface-elevated: #1a1f2a;
    --surface-hover: #1e2430;

    --border: rgba(255, 255, 255, 0.07);
    --border-light: rgba(255, 255, 255, 0.04);
    --border-hover: rgba(255, 255, 255, 0.14);
    --border-accent: rgba(59, 130, 246, 0.3);

    --text-primary: #f8fafc;
    --text-secondary: #94a3b8;
    --text-muted: #64748b;
    --text-dim: #475569;

    --accent: #3b82f6;
    --accent-hover: #2563eb;
    --accent-soft: rgba(59, 130, 246, 0.08);

    --emerald: #10b981;
    --emerald-soft: rgba(16, 185, 129, 0.08);

    --amber: #f59e0b;
    --rose: #f43f5e;
}

/* Base App Setup */
html, body, .stApp {
    background-color: var(--bg) !important;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, sans-serif !important;
    color: var(--text-primary) !important;
    letter-spacing: -0.01em;
}

[data-testid="stAppViewContainer"] {
    background: var(--bg) !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu, footer, [data-testid="stDecoration"] {
    display: none !important;
}

/* Sidebar Customization */
[data-testid="stSidebar"] {
    background-color: #0c0e13 !important;
    border-right: 1px solid var(--border) !important;
}

[data-testid="stSidebar"] .block-container {
    padding-top: 1.25rem !important;
    padding-bottom: 2rem !important;
    max-width: 100% !important;
}

.sidebar-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    padding-bottom: 14px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 14px;
}

.sidebar-logo {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: #181d27;
    border: 1px solid var(--border-accent);
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 15px;
    color: var(--accent);
}

.sidebar-title {
    font-weight: 700;
    font-size: 15px;
    color: var(--text-primary);
    line-height: 1.1;
}

.sidebar-subtitle {
    font-size: 9.5px;
    font-weight: 600;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-top: 2px;
}

.sidebar-section-title {
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.08em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-top: 16px;
    margin-bottom: 8px;
    display: flex;
    align-items: center;
    gap: 6px;
}

/* Main Container */
.block-container {
    max-width: 1180px !important;
    padding: 1rem 2rem 5rem !important;
}

/* Telemetry Pill System */
.telemetry-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 6px;
    font-size: 11px;
    font-weight: 500;
    border: 1px solid var(--border);
    background: var(--surface);
    color: var(--text-secondary);
}

.telemetry-pill.ready {
    border-color: rgba(16, 185, 129, 0.25);
    background: var(--emerald-soft);
    color: var(--emerald);
}

.telemetry-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--emerald);
}

.telemetry-dot.empty {
    background: var(--amber);
}

/* Standard Buttons */
.stButton > button {
    border-radius: 8px !important;
    border: 1px solid var(--border) !important;
    background: var(--surface) !important;
    color: var(--text-secondary) !important;
    font-size: 12.5px !important;
    font-weight: 600 !important;
    padding: 6px 14px !important;
    transition: all 0.15s ease !important;
}

.stButton > button:hover {
    border-color: var(--border-hover) !important;
    background: var(--surface-hover) !important;
    color: var(--text-primary) !important;
    transform: translateY(-1px);
}

.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    border: 1px solid rgba(255, 255, 255, 0.1) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3) !important;
}

.stButton > button[kind="primary"]:hover {
    background: var(--accent-hover) !important;
    box-shadow: 0 3px 12px rgba(59, 130, 246, 0.25) !important;
    transform: translateY(-1px);
}

/* Hero Section (Clean Minimalist) */
.hero-box {
    text-align: center;
    padding: 32px 16px 20px;
    max-width: 760px;
    margin: 0 auto;
}

.hero-tag {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    border: 1px solid var(--border-accent);
    background: var(--accent-soft);
    color: var(--accent);
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    margin-bottom: 12px;
}

.hero-box h1 {
    font-size: clamp(28px, 4vw, 42px);
    font-weight: 800;
    line-height: 1.15;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin: 8px 0 12px;
}

.hero-box h1 span {
    color: var(--accent);
}

.hero-box p {
    font-size: 13.5px;
    color: var(--text-secondary);
    max-width: 540px;
    margin: 0 auto 18px;
    line-height: 1.6;
}

/* Executive Suggestion Chips */
.suggestion-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(230px, 1fr));
    gap: 8px;
    max-width: 820px;
    margin: 12px auto 24px;
}

/* Chat Messages */
[data-testid="stChatMessage"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    padding: 16px 20px !important;
    margin-bottom: 14px !important;
}

[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) {
    background: var(--surface-card) !important;
    border-color: rgba(255, 255, 255, 0.08) !important;
}

.assistant-meta-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 10px;
    margin-bottom: 12px;
    border-bottom: 1px solid var(--border);
}

.assistant-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 10px;
    font-weight: 700;
    color: var(--text-secondary);
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.assistant-badge-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    background: var(--accent);
}

.grounding-status-pill {
    display: inline-flex;
    align-items: center;
    gap: 5px;
    font-size: 10px;
    font-weight: 600;
    color: var(--emerald);
    background: var(--emerald-soft);
    padding: 2px 8px;
    border-radius: 4px;
    border: 1px solid rgba(16, 185, 129, 0.2);
    font-family: ui-monospace, monospace;
}

/* Perplexity-Style Interactive Source Chips */
.sources-header {
    display: flex;
    align-items: center;
    gap: 6px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.06em;
    color: var(--text-muted);
    text-transform: uppercase;
    margin-top: 14px;
    margin-bottom: 8px;
}

.source-chips-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-bottom: 12px;
}

.source-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--surface-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 9px;
    font-size: 11px;
    color: var(--text-secondary);
    transition: all 0.15s ease;
}

.source-chip:hover {
    border-color: var(--border-accent);
    background: var(--surface-elevated);
    color: var(--text-primary);
}

.source-chip-index {
    font-weight: 700;
    font-size: 10px;
    color: var(--accent);
    font-family: ui-monospace, monospace;
}

.source-chip-name {
    font-weight: 600;
    max-width: 180px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.source-chip-page {
    font-size: 10px;
    color: var(--text-muted);
    font-family: ui-monospace, monospace;
}

.source-chip-score {
    font-size: 9.5px;
    padding: 1px 5px;
    background: rgba(255, 255, 255, 0.05);
    border-radius: 4px;
    font-family: ui-monospace, monospace;
    color: var(--emerald);
}

/* Evidence Drawer / Card */
.evidence-card {
    background: var(--surface-card);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 14px;
    margin-bottom: 8px;
}

.evidence-quote {
    background: rgba(0, 0, 0, 0.2);
    border-left: 2px solid var(--accent);
    padding: 6px 10px;
    border-radius: 0 4px 4px 0;
    font-size: 12px;
    color: var(--text-secondary);
    line-height: 1.5;
    margin-top: 6px;
}

/* Minimalist Audit Trace */
div[data-testid="stExpander"] {
    background: var(--surface) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    margin-top: 10px !important;
}

div[data-testid="stExpander"] summary {
    font-weight: 600 !important;
    font-size: 11.5px !important;
    color: var(--text-muted) !important;
}

div[data-testid="stExpander"] summary:hover {
    color: var(--text-primary) !important;
}

.trace-item {
    padding: 8px 12px;
    border-left: 2px solid var(--accent);
    background: var(--surface-card);
    border-radius: 0 6px 6px 0;
    margin-bottom: 8px;
    font-size: 11px;
}

.trace-item-title {
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 2px;
}

/* Document Hub Cards */
.doc-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    margin-bottom: 10px;
    transition: all 0.15s ease;
}

.doc-card:hover {
    border-color: var(--border-hover);
    background: var(--surface-card);
}

.doc-type-badge {
    padding: 2px 6px;
    border-radius: 4px;
    font-size: 9.5px;
    font-weight: 700;
    text-transform: uppercase;
    font-family: ui-monospace, monospace;
}

.doc-type-badge.pdf {
    background: rgba(244, 63, 94, 0.1);
    color: #fb7185;
    border: 1px solid rgba(244, 63, 94, 0.25);
}

.doc-type-badge.docx {
    background: rgba(59, 130, 246, 0.1);
    color: #60a5fa;
    border: 1px solid rgba(59, 130, 246, 0.25);
}

.doc-type-badge.text {
    background: rgba(16, 185, 129, 0.1);
    color: #34d399;
    border: 1px solid rgba(16, 185, 129, 0.25);
}

.doc-type-badge.image {
    background: rgba(168, 85, 247, 0.1);
    color: #c084fc;
    border: 1px solid rgba(168, 85, 247, 0.25);
}

/* File Uploader styling */
[data-testid="stFileUploader"] section {
    background: var(--surface) !important;
    border: 1px dashed var(--border) !important;
    border-radius: 10px !important;
    padding: 18px !important;
    transition: all 0.15s ease;
}

[data-testid="stFileUploader"] section:hover {
    border-color: var(--border-hover) !important;
}

/* Chat Input Styling */
[data-testid="stChatInput"] {
    background: #0d1015 !important;
    border: 1px solid var(--border) !important;
    border-radius: 12px !important;
    box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4) !important;
    padding: 4px !important;
}

[data-testid="stChatInput"]:focus-within {
    border-color: var(--border-accent) !important;
}

[data-testid="stChatInput"] textarea {
    font-size: 13.5px !important;
    color: var(--text-primary) !important;
}

/* Markdown Content Styling within Messages */
[data-testid="stChatMessage"] table {
    width: 100% !important;
    border-collapse: collapse !important;
    margin: 12px 0 !important;
    font-size: 12.5px !important;
}

[data-testid="stChatMessage"] th {
    background: var(--surface-elevated) !important;
    color: var(--text-primary) !important;
    font-weight: 700 !important;
    text-align: left !important;
    padding: 8px 12px !important;
    border: 1px solid var(--border) !important;
}

[data-testid="stChatMessage"] td {
    padding: 8px 12px !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
}

[data-testid="stChatMessage"] tr:nth-child(even) {
    background: rgba(255, 255, 255, 0.015) !important;
}

[data-testid="stChatMessage"] ul, [data-testid="stChatMessage"] ol {
    margin-top: 6px !important;
    margin-bottom: 10px !important;
    padding-left: 22px !important;
}

[data-testid="stChatMessage"] li {
    margin-bottom: 4px !important;
    line-height: 1.6 !important;
    color: var(--text-secondary) !important;
}

[data-testid="stChatMessage"] strong {
    color: var(--text-primary) !important;
}
"""


def apply_global_styles():
    st.html(f"<style>{CSS}</style>")
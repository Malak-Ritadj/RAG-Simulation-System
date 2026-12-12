import hashlib
import html
import json
import time
import uuid
from pathlib import Path

import faiss
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.document_processing.extractor import extract_document
from src.document_processing.chunker import chunk_text

from src.embeddings.embedder import (
    load_embedding_model,
    generate_embeddings,
    MODEL_NAME
)

from src.retrieval.vector_store import (
    create_faiss_index,
    save_vector_store,
    load_vector_store,
    INDEX_PATH,
    METADATA_PATH
)

from src.retrieval.retriever import retrieve_documents
from src.generation.llm import generate_answer


# ============================================================
# 1. APPLICATION CONFIGURATION & BLUE TECH DESIGN SYSTEM
# ============================================================

st.set_page_config(
    page_title="RAG Simulation — Intelligent Document Retrieval & Analysis",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded"
)

UPLOAD_DIR = Path("data/uploads")
VECTOR_DIR = Path("data/vector_store")
EXPERIMENTS_PATH = Path("data/experiment_history.csv")
EVALUATION_QUESTIONS_PATH = Path("evaluation_questions.json")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
VECTOR_DIR.mkdir(parents=True, exist_ok=True)

THEME_TOKENS = {
    "light": {
        "bg_main": "#F5F8FF",
        "bg_gradient": "radial-gradient(circle at 12% 0%, rgba(37, 99, 235, 0.06) 0%, rgba(245, 248, 255, 0) 48%), #F5F8FF",
        "surface": "#FFFFFF",
        "surface_alt": "#EEF3FC",
        "alert_bg": "#EBF2FF",
        "sidebar_bg": "#FFFFFF",
        "header_bg": "rgba(245, 248, 255, 0.92)",
        "text_primary": "#172033",
        "text_secondary": "#334155",
        "text_muted": "#475569",
        "border": "#DCE4F5",
        "border_strong": "#B8C8E8",
        "primary": "#2563EB",
        "electric": "#3B82F6",
        "cyan": "#0369A1",
        "accent_gradient": "linear-gradient(135deg, #2563EB 0%, #3B82F6 60%, #06B6D4 100%)",
        "focus_ring": "rgba(37, 99, 235, 0.16)",
        "shadow_card": "0 4px 18px rgba(11, 18, 32, 0.04), 0 1px 3px rgba(11, 18, 32, 0.03)",
        "shadow_hover": "0 10px 26px rgba(37, 99, 235, 0.10), 0 2px 6px rgba(11, 18, 32, 0.04)",
        "code_bg": "#E6EEFC",
        "badge_ready_bg": "rgba(6, 182, 212, 0.14)",
        "badge_ready_border": "rgba(6, 182, 212, 0.40)",
        "badge_ready_text": "#0E7490",
        "badge_off_bg": "rgba(239, 68, 68, 0.12)",
        "badge_off_border": "rgba(239, 68, 68, 0.35)",
        "badge_off_text": "#B91C1C",
        "dot_ready": "#06B6D4",
        "dot_off": "#EF4444",
        "plot_bg": "#FFFFFF",
        "plot_grid": "#E8EFFB",
        "plot_bar": "#2563EB",
        "plot_line": "#3B82F6",
        "plot_marker": "#06B6D4",
        "hover_bg": "#111C33",
        "hover_fg": "#FFFFFF"
    },
    "dark": {
        "bg_main": "#0B1220",
        "bg_gradient": "radial-gradient(circle at 15% 0%, rgba(59, 130, 246, 0.12) 0%, rgba(11, 18, 32, 0) 50%), #0B1220",
        "surface": "#111C33",
        "surface_alt": "#162442",
        "alert_bg": "#152544",
        "sidebar_bg": "#0E172A",
        "header_bg": "rgba(11, 18, 32, 0.92)",
        "text_primary": "#F8FAFC",
        "text_secondary": "#E2E8F0",
        "text_muted": "#CBD5E1",
        "border": "#223454",
        "border_strong": "#334C78",
        "primary": "#2563EB",
        "electric": "#3B82F6",
        "cyan": "#38BDF8",
        "accent_gradient": "linear-gradient(135deg, #2563EB 0%, #3B82F6 58%, #06B6D4 100%)",
        "focus_ring": "rgba(59, 130, 246, 0.25)",
        "shadow_card": "0 6px 22px rgba(0, 0, 0, 0.28), 0 1px 3px rgba(0, 0, 0, 0.2)",
        "shadow_hover": "0 12px 28px rgba(37, 99, 235, 0.22), 0 2px 8px rgba(0, 0, 0, 0.3)",
        "code_bg": "#1B2D50",
        "badge_ready_bg": "rgba(6, 182, 212, 0.18)",
        "badge_ready_border": "rgba(6, 182, 212, 0.45)",
        "badge_ready_text": "#67E8F9",
        "badge_off_bg": "rgba(248, 113, 113, 0.18)",
        "badge_off_border": "rgba(248, 113, 113, 0.42)",
        "badge_off_text": "#FECACA",
        "dot_ready": "#22D3EE",
        "dot_off": "#F87171",
        "plot_bg": "#111C33",
        "plot_grid": "#1C2C49",
        "plot_bar": "#3B82F6",
        "plot_line": "#3B82F6",
        "plot_marker": "#06B6D4",
        "hover_bg": "#0B1220",
        "hover_fg": "#F8FAFC"
    }
}


def get_theme_tokens() -> dict:
    mode = st.session_state.get("theme_mode", "light")
    return THEME_TOKENS.get(mode, THEME_TOKENS["light"])


def inject_blue_tech_styles():
    """Apply high-contrast Blue Technology AI SaaS styling for Light and Dark modes."""
    t = get_theme_tokens()
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {{
            --bg-main: {t["bg_main"]};
            --surface: {t["surface"]};
            --surface-alt: {t["surface_alt"]};
            --text-primary: {t["text_primary"]};
            --text-secondary: {t["text_secondary"]};
            --border-color: {t["border"]};
            --primary-blue: {t["primary"]};
            --electric-blue: {t["electric"]};
            --cyan-accent: {t["cyan"]};
        }}

        html, body, [class*="css"] {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            color: {t["text_primary"]};
            transition: background-color 0.2s ease, color 0.2s ease, border-color 0.2s ease;
        }}

        .stApp {{
            background: {t["bg_gradient"]};
            color: {t["text_primary"]};
        }}

        header[data-testid="stHeader"] {{
            background-color: {t["header_bg"]};
            backdrop-filter: blur(10px);
            border-bottom: 1px solid {t["border"]};
        }}

        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] svg {{
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
        }}

        .main .block-container {{
            max-width: 1260px;
            padding-top: 2rem;
            padding-bottom: 4rem;
            padding-left: 2.5rem;
            padding-right: 2.5rem;
        }}

        @media (max-width: 768px) {{
            .main .block-container {{
                padding-left: 1.15rem;
                padding-right: 1.15rem;
                padding-top: 1.35rem;
            }}
        }}

        /* High-Contrast Typography Across All Containers, States & Translated Nodes */
        h1, h2, h3, h4, h5, h6 {{
            color: {t["text_primary"]} !important;
            letter-spacing: -0.02em !important;
            opacity: 1 !important;
        }}

        h2 {{
            font-size: 1.22rem !important;
            font-weight: 600 !important;
            margin-top: 1.1rem !important;
        }}

        h3 {{
            font-size: 1.04rem !important;
            font-weight: 600 !important;
        }}

        [data-testid="stMarkdownContainer"],
        [data-testid="stMarkdownContainer"] p,
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMarkdownContainer"] em,
        [data-testid="stMarkdownContainer"] font,
        [data-testid="stWidgetLabel"],
        [data-testid="stWidgetLabel"] p,
        [data-testid="stWidgetLabel"] label,
        [data-testid="stWidgetLabel"] span,
        [data-testid="stWidgetLabel"] font,
        label,
        .stMarkdown {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
            line-height: 1.58;
        }}

        .stCaption,
        [data-testid="stCaptionContainer"],
        [data-testid="stCaptionContainer"] p,
        [data-testid="stCaptionContainer"] span,
        [data-testid="stCaptionContainer"] font,
        small {{
            color: {t["text_secondary"]} !important;
            opacity: 1 !important;
        }}

        hr {{
            border: none !important;
            border-top: 1px solid {t["border"]} !important;
            margin: 1.5rem 0 !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            background-color: {t["sidebar_bg"]} !important;
            border-right: 1px solid {t["border"]} !important;
        }}

        section[data-testid="stSidebar"] > div {{
            padding-top: 1.35rem;
            padding-left: 1.1rem;
            padding-right: 1.1rem;
            padding-bottom: 1rem;
        }}

        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 10px !important;
            color: {t["text_primary"]} !important;
            font-weight: 500 !important;
        }}

        /* Selectbox & Dropdown Menu Readability */
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] font,
        div[data-baseweb="select"] svg {{
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        ul[role="listbox"],
        div[data-baseweb="popover"] > div {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            color: {t["text_primary"]} !important;
        }}

        li[role="option"] {{
            color: {t["text_primary"]} !important;
            background-color: {t["surface"]} !important;
        }}

        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text_primary"]} !important;
        }}

        /* Metric Cards */
        div[data-testid="stMetric"] {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 1.1rem 1.25rem;
            box-shadow: {t["shadow_card"]};
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }}

        div[data-testid="stMetric"]:hover {{
            transform: translateY(-2px);
            border-color: {t["electric"]};
            box-shadow: {t["shadow_hover"]};
        }}

        div[data-testid="stMetric"] label[data-testid="stMetricLabel"],
        div[data-testid="stMetric"] label[data-testid="stMetricLabel"] p,
        div[data-testid="stMetric"] label[data-testid="stMetricLabel"] font {{
            font-size: 0.72rem !important;
            font-weight: 600 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.08em !important;
            color: {t["text_secondary"]} !important;
            opacity: 1 !important;
        }}

        div[data-testid="stMetric"] div[data-testid="stMetricValue"],
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] div,
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] font {{
            font-size: 1.55rem !important;
            font-weight: 700 !important;
            color: {t["text_primary"]} !important;
            letter-spacing: -0.025em !important;
            opacity: 1 !important;
        }}

        section[data-testid="stSidebar"] div[data-testid="stMetric"] {{
            background-color: {t["surface_alt"]};
            padding: 0.72rem 0.9rem;
            border-radius: 10px;
            box-shadow: none;
        }}

        section[data-testid="stSidebar"] div[data-testid="stMetric"]:hover {{
            transform: none;
            box-shadow: none;
        }}

        section[data-testid="stSidebar"] div[data-testid="stMetric"] div[data-testid="stMetricValue"],
        section[data-testid="stSidebar"] div[data-testid="stMetric"] div[data-testid="stMetricValue"] div {{
            font-size: 1.2rem !important;
        }}

        /* Primary & Secondary Buttons */
        button[kind="primary"],
        .stButton > button[data-testid="baseButton-primary"] {{
            background: {t["accent_gradient"]} !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 0.88rem !important;
            padding: 0.55rem 1.2rem !important;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.25) !important;
            transition: transform 0.15s ease, filter 0.15s ease, box-shadow 0.15s ease !important;
        }}

        button[kind="primary"] p,
        button[kind="primary"] span,
        button[kind="primary"] font,
        .stButton > button[data-testid="baseButton-primary"] p,
        .stButton > button[data-testid="baseButton-primary"] span,
        .stButton > button[data-testid="baseButton-primary"] font {{
            color: #FFFFFF !important;
            opacity: 1 !important;
        }}

        button[kind="primary"]:hover,
        .stButton > button[data-testid="baseButton-primary"]:hover {{
            transform: translateY(-1px) !important;
            filter: brightness(1.06) !important;
            box-shadow: 0 6px 18px rgba(59, 130, 246, 0.35) !important;
        }}

        button[kind="secondary"],
        .stButton > button[data-testid="baseButton-secondary"],
        .stDownloadButton > button {{
            background-color: {t["surface"]} !important;
            color: {t["text_primary"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 10px !important;
            font-weight: 500 !important;
            font-size: 0.86rem !important;
            padding: 0.5rem 1.1rem !important;
            transition: all 0.15s ease !important;
        }}

        button[kind="secondary"] p,
        button[kind="secondary"] span,
        button[kind="secondary"] font,
        .stButton > button[data-testid="baseButton-secondary"] p,
        .stButton > button[data-testid="baseButton-secondary"] span,
        .stButton > button[data-testid="baseButton-secondary"] font,
        .stDownloadButton > button p,
        .stDownloadButton > button span,
        .stDownloadButton > button font {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        button[kind="secondary"]:hover,
        .stButton > button[data-testid="baseButton-secondary"]:hover,
        .stDownloadButton > button:hover {{
            border-color: {t["electric"]} !important;
            background-color: {t["surface_alt"]} !important;
        }}

        /* Small Corner Theme Toggle Button */
        .corner-theme-btn .stButton > button {{
            width: 1.9rem !important;
            height: 1.9rem !important;
            min-height: 1.9rem !important;
            padding: 0 !important;
            border-radius: 8px !important;
            font-size: 0.85rem !important;
            line-height: 1 !important;
            display: inline-flex !important;
            align-items: center !important;
            justify-content: center !important;
            background-color: {t["surface_alt"]} !important;
            border: 1px solid {t["border_strong"]} !important;
        }}

        /* Inputs, Textareas & Number Inputs (Including Disabled Textareas) */
        .stTextInput > div > div > input,
        .stTextArea > div > div > textarea,
        .stNumberInput > div > div > input,
        div[data-baseweb="select"] > div {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 10px !important;
            color: {t["text_primary"]} !important;
            -webkit-text-fill-color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        .stTextArea textarea:disabled,
        .stTextArea textarea[disabled] {{
            background-color: {t["surface_alt"]} !important;
            color: {t["text_primary"]} !important;
            -webkit-text-fill-color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder {{
            color: {t["text_muted"]} !important;
            -webkit-text-fill-color: {t["text_muted"]} !important;
            opacity: 1 !important;
        }}

        .stTextInput > div > div > input:focus,
        .stTextArea > div > div > textarea:focus,
        .stNumberInput > div > div > input:focus {{
            border-color: {t["electric"]} !important;
            box-shadow: 0 0 0 3px {t["focus_ring"]} !important;
        }}

        .stNumberInput button {{
            color: {t["text_primary"]} !important;
            background-color: {t["surface_alt"]} !important;
        }}

        /* Sliders */
        div[data-baseweb="slider"] div[role="slider"] {{
            background-color: {t["electric"]} !important;
            border: 2px solid #FFFFFF !important;
            box-shadow: 0 0 0 2px {t["primary"]} !important;
        }}

        div[data-testid="stSlider"] [data-testid="stTickBarMin"],
        div[data-testid="stSlider"] [data-testid="stTickBarMax"],
        div[data-testid="stSlider"] div,
        div[data-testid="stSlider"] span,
        div[data-testid="stSlider"] font {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        /* File Uploader */
        section[data-testid="stFileUploaderDropzone"] {{
            background-color: {t["surface"]} !important;
            border: 1.5px dashed {t["border_strong"]} !important;
            border-radius: 12px !important;
            padding: 1.6rem !important;
            transition: border-color 0.18s ease, background-color 0.18s ease;
        }}

        section[data-testid="stFileUploaderDropzone"] span,
        section[data-testid="stFileUploaderDropzone"] small,
        section[data-testid="stFileUploaderDropzone"] div,
        section[data-testid="stFileUploaderDropzone"] font,
        [data-testid="stFileUploaderFileName"] {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        section[data-testid="stFileUploaderDropzone"]:hover {{
            border-color: {t["electric"]} !important;
            background-color: {t["surface_alt"]} !important;
        }}

        /* Expanders */
        details[data-testid="stExpander"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
            box-shadow: {t["shadow_card"]} !important;
            margin-bottom: 0.65rem !important;
            overflow: hidden;
            transition: border-color 0.18s ease;
        }}

        details[data-testid="stExpander"]:hover {{
            border-color: {t["border_strong"]} !important;
        }}

        details[data-testid="stExpander"] summary,
        details[data-testid="stExpander"] summary p,
        details[data-testid="stExpander"] summary span,
        details[data-testid="stExpander"] summary font,
        details[data-testid="stExpander"] summary svg {{
            font-weight: 500 !important;
            color: {t["text_primary"]} !important;
            fill: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        details[data-testid="stExpander"] summary {{
            padding: 0.82rem 1.05rem !important;
        }}

        /* Alerts (Solid High-Contrast Fill + Crisp Text) */
        div[data-testid="stAlert"],
        div[data-testid="stAlert"] > div {{
            background-color: {t["alert_bg"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-left: 4px solid {t["electric"]} !important;
            border-radius: 10px !important;
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] span,
        div[data-testid="stAlert"] div,
        div[data-testid="stAlert"] font,
        div[data-testid="stAlert"] svg {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        /* Dataframes */
        div[data-testid="stDataFrame"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
            padding: 0.25rem !important;
            box-shadow: {t["shadow_card"]} !important;
        }}

        /* Chat Messages & Input */
        div[data-testid="stChatMessage"] {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 12px !important;
            padding: 1.05rem 1.25rem !important;
            margin-bottom: 0.8rem !important;
            box-shadow: {t["shadow_card"]} !important;
        }}

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] font {{
            color: {t["text_primary"]} !important;
            opacity: 1 !important;
        }}

        div[data-testid="stChatInput"] > div {{
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border_strong"]} !important;
            border-radius: 12px !important;
        }}

        div[data-testid="stChatInput"] textarea {{
            color: {t["text_primary"]} !important;
            -webkit-text-fill-color: {t["text_primary"]} !important;
        }}

        div[data-testid="stChatInput"] textarea::placeholder {{
            color: {t["text_muted"]} !important;
            -webkit-text-fill-color: {t["text_muted"]} !important;
        }}

        div[data-testid="stChatInput"] > div:focus-within {{
            border-color: {t["electric"]} !important;
            box-shadow: 0 0 0 3px {t["focus_ring"]} !important;
        }}

        /* Custom Blue Tech UI Components */
        .bt-top-bar {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 14px;
            padding: 1.35rem 1.6rem;
            margin-bottom: 1.5rem;
            box-shadow: {t["shadow_card"]};
            position: relative;
            overflow: hidden;
        }}

        .bt-top-bar::before {{
            content: "";
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: {t["accent_gradient"]};
        }}

        .bt-kicker {{
            display: inline-flex;
            align-items: center;
            gap: 0.45rem;
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.09em;
            color: {t["cyan"]} !important;
            margin-bottom: 0.35rem;
        }}

        .bt-page-title {{
            font-size: 1.85rem;
            font-weight: 700;
            color: {t["text_primary"]} !important;
            line-height: 1.2;
            letter-spacing: -0.025em;
            margin: 0 0 0.35rem 0;
        }}

        .bt-page-desc {{
            font-size: 0.94rem;
            color: {t["text_secondary"]} !important;
            margin: 0;
            max-width: 820px;
        }}

        .bt-brand-box {{
            background: {t["surface_alt"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 1rem;
        }}

        .bt-brand-name {{
            font-size: 1.12rem;
            font-weight: 700;
            color: {t["text_primary"]} !important;
            letter-spacing: -0.02em;
            line-height: 1.2;
        }}

        .bt-brand-sub {{
            font-size: 0.76rem;
            color: {t["text_secondary"]} !important;
            margin-top: 0.2rem;
        }}

        .bt-card {{
            background-color: {t["surface"]};
            border: 1px solid {t["border"]};
            border-radius: 12px;
            padding: 1.1rem 1.2rem;
            box-shadow: {t["shadow_card"]};
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }}

        .bt-card:hover {{
            transform: translateY(-2px);
            border-color: {t["electric"]};
            box-shadow: {t["shadow_hover"]};
        }}

        .bt-stage-tag {{
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.72rem;
            font-weight: 600;
            color: {t["electric"]} !important;
            margin-bottom: 0.28rem;
        }}

        .bt-stage-name {{
            font-size: 0.95rem;
            font-weight: 600;
            color: {t["text_primary"]} !important;
            margin-bottom: 0.25rem;
        }}

        .bt-stage-text {{
            font-size: 0.84rem;
            color: {t["text_secondary"]} !important;
            line-height: 1.48;
        }}

        .bt-status-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.36rem;
            padding: 0.24rem 0.62rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
        }}

        .bt-status-ready {{
            background-color: {t["badge_ready_bg"]};
            border: 1px solid {t["badge_ready_border"]};
            color: {t["badge_ready_text"]} !important;
        }}

        .bt-status-off {{
            background-color: {t["badge_off_bg"]};
            border: 1px solid {t["badge_off_border"]};
            color: {t["badge_off_text"]} !important;
        }}

        .bt-dot-ready {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: {t["dot_ready"]};
            display: inline-block;
            flex-shrink: 0;
        }}

        .bt-dot-off {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: {t["dot_off"]};
            display: inline-block;
            flex-shrink: 0;
        }}

        .bt-info-row {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 0.6rem;
            padding: 0.48rem 0;
            border-bottom: 1px solid {t["border"]};
            font-size: 0.82rem;
        }}

        .bt-info-row:last-child {{
            border-bottom: none;
        }}

        .bt-info-label {{
            color: {t["text_secondary"]} !important;
            flex-shrink: 0;
        }}

        .bt-info-val {{
            color: {t["text_primary"]} !important;
            font-family: 'JetBrains Mono', monospace;
            font-size: 0.75rem;
            font-weight: 500;
            text-align: right;
            word-break: break-word;
        }}

        .bt-answer-box {{
            background-color: {t["surface"]};
            border: 1px solid {t["border_strong"]};
            border-left: 4px solid {t["electric"]};
            border-radius: 12px;
            padding: 1.25rem 1.45rem;
            box-shadow: {t["shadow_card"]};
            color: {t["text_primary"]} !important;
            font-size: 0.96rem;
            line-height: 1.65;
        }}

        code {{
            background-color: {t["code_bg"]} !important;
            color: {t["text_primary"]} !important;
            font-family: 'JetBrains Mono', monospace !important;
            padding: 0.14rem 0.4rem !important;
            border-radius: 5px !important;
            font-size: 0.82em !important;
            opacity: 1 !important;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )


def render_page_header(kicker: str, title: str, subtitle: str, index_ready: bool):
    """Render a consistent top navigation header with title, description, and status pill."""
    t = get_theme_tokens()
    pill_html = (
        '<span class="bt-status-pill bt-status-ready"><span class="bt-dot-ready"></span>FAISS Ready</span>'
        if index_ready
        else '<span class="bt-status-pill bt-status-off"><span class="bt-dot-off"></span>Index Not Ready</span>'
    )
    st.markdown(
        f"""
        <div class="bt-top-bar">
            <div style="display:flex; justify-content:space-between; align-items:flex-start; gap:1rem; flex-wrap:wrap;">
                <div>
                    <div class="bt-kicker">
                        <span style="width:6px; height:6px; border-radius:50%; background:{t["cyan"]}; display:inline-block;"></span>
                        <span>{html.escape(kicker)}</span>
                    </div>
                    <h1 class="bt-page-title">{html.escape(title)}</h1>
                    <p class="bt-page-desc">{html.escape(subtitle)}</p>
                </div>
                <div style="padding-top:0.15rem;">
                    {pill_html}
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def apply_blue_tech_plotly_theme(fig):
    """Style Plotly charts consistently for active Light or Dark mode."""
    t = get_theme_tokens()
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=t["plot_bg"],
        font=dict(
            family="Inter, -apple-system, sans-serif",
            color=t["text_primary"],
            size=12
        ),
        title=dict(
            font=dict(
                family="Inter, sans-serif",
                size=14,
                color=t["text_primary"]
            ),
            x=0.01,
            xanchor="left"
        ),
        margin=dict(l=24, r=24, t=48, b=32),
        xaxis=dict(
            showgrid=False,
            linecolor=t["border"],
            tickfont=dict(color=t["text_secondary"], size=11),
            title_font=dict(color=t["text_primary"], size=12)
        ),
        yaxis=dict(
            showgrid=True,
            gridcolor=t["plot_grid"],
            zerolinecolor=t["border"],
            tickfont=dict(color=t["text_secondary"], size=11),
            title_font=dict(color=t["text_primary"], size=12)
        ),
        hoverlabel=dict(
            bgcolor=t["hover_bg"],
            font_color=t["hover_fg"],
            font_family="Inter, sans-serif"
        )
    )
    fig.update_traces(
        marker_color=t["plot_bar"],
        marker_line_color=t["cyan"],
        marker_line_width=1,
        selector=dict(type="bar")
    )
    fig.update_traces(
        line=dict(color=t["plot_line"], width=2.4),
        marker=dict(color=t["plot_marker"], size=7, line=dict(color=t["text_primary"], width=1)),
        selector=dict(type="scatter")
    )
    return fig


# ============================================================
# 2. SESSION STATE
# ============================================================

def initialize_session_state():

    defaults = {
        "documents": {},
        "chunks": [],
        "index": None,
        "metadata": [],
        "embedding_model": None,
        "query_history": [],
        "chat_history": [],
        "chunk_size": 500,
        "chunk_overlap": 100,
        "last_simulation": None,
        "documents_loaded": False,
        "experiment_history_loaded": False,
        "retrieval_evaluation_results": None,
        "theme_mode": "light"
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    # Load previously uploaded documents when the app starts.
    if not st.session_state.documents_loaded:
        load_saved_documents()
        st.session_state.documents_loaded = True

    # Restore experiment history once per Streamlit session.
    if not st.session_state.experiment_history_loaded:
        if EXPERIMENTS_PATH.exists():
            try:
                history_df = pd.read_csv(EXPERIMENTS_PATH)
                st.session_state.query_history = history_df.to_dict("records")
            except Exception as error:
                st.warning(f"Could not load experiment history: {error}")
        st.session_state.experiment_history_loaded = True


def save_experiment_history():
    """Persist all recorded experiments to a CSV file."""
    history_df = pd.DataFrame(st.session_state.query_history)
    temporary_path = EXPERIMENTS_PATH.with_suffix(".tmp")
    history_df.to_csv(temporary_path, index=False, encoding="utf-8-sig")
    temporary_path.replace(EXPERIMENTS_PATH)


def load_saved_documents():

    for file_path in UPLOAD_DIR.iterdir():

        if not file_path.is_file():
            continue

        if file_path.suffix.lower() not in [".pdf", ".txt", ".docx"]:
            continue

        try:
            file_bytes = file_path.read_bytes()

            text = extract_document(
                file_path.name,
                file_bytes
            )

            document_id = str(uuid.uuid4())

            chunks = chunk_text(
                text=text,
                document_id=document_id,
                document_name=file_path.name,
                chunk_size=st.session_state.chunk_size,
                overlap=st.session_state.chunk_overlap
            )

            st.session_state.documents[document_id] = {
                "document_id": document_id,
                "filename": file_path.name,
                "text": text,
                "chunks": chunks,
                "file_path": str(file_path),
                "size": len(file_bytes)
            }

        except Exception as error:
            st.warning(
                f"Could not load {file_path.name}: {error}"
            )

    refresh_all_chunks()


def refresh_all_chunks():

    all_chunks = []

    for document in st.session_state.documents.values():
        all_chunks.extend(document["chunks"])

    st.session_state.chunks = all_chunks


def clear_vector_store():

    if INDEX_PATH.exists():
        INDEX_PATH.unlink()

    if METADATA_PATH.exists():
        METADATA_PATH.unlink()

    st.session_state.index = None
    st.session_state.metadata = []


def invalidate_vector_store():

    clear_vector_store()
    st.session_state.last_simulation = None


initialize_session_state()
inject_blue_tech_styles()


# ============================================================
# 3. MODEL LOADING
# ============================================================

@st.cache_resource
def get_embedding_model():

    return load_embedding_model()


# ============================================================
# 4. GENERAL FUNCTIONS
# ============================================================

def format_time(seconds):

    return f"{seconds:.4f} seconds"


def get_total_characters():

    return sum(
        len(document["text"])
        for document in st.session_state.documents.values()
    )


def get_document_count():

    return len(st.session_state.documents)


def get_chunk_count():

    return len(st.session_state.chunks)


def build_context(results):

    return "\n\n".join(
        result["text"]
        for result in results
    )


def calculate_keyword_precision(retrieved_chunks, relevant_keywords, top_k):
    """Estimate Precision@K by matching expected keywords in retrieved chunks.

    This is a keyword-based proxy for relevance, not a human-annotated
    relevance judgment. Precision@K uses K as its denominator.
    """
    if top_k <= 0:
        raise ValueError("Top-K must be positive.")

    keywords = [
        str(keyword).strip().casefold()
        for keyword in relevant_keywords
        if str(keyword).strip()
    ]
    if not keywords:
        raise ValueError("Each evaluation question needs relevant keywords.")

    evaluated = []
    relevant_count = 0

    for chunk in retrieved_chunks[:top_k]:
        chunk_text = str(chunk.get("text", "")).casefold()
        matched = [keyword for keyword in keywords if keyword in chunk_text]
        is_relevant = bool(matched)
        relevant_count += int(is_relevant)

        evaluated.append({
            "document": chunk.get("document_name", "Unknown"),
            "chunk_index": chunk.get("chunk_index", "Unknown"),
            "relevant_by_keyword": is_relevant,
            "matched_keywords": ", ".join(matched)
        })

    return {
        "precision_at_k": relevant_count / top_k,
        "relevant_chunks": relevant_count,
        "retrieved_chunks": len(retrieved_chunks[:top_k]),
        "evaluated_chunks": evaluated
    }


def run_retrieval_evaluation(top_k=5, similarity_threshold=0.20):
    """Run the evaluation questions against the current FAISS index."""
    if st.session_state.index is None or st.session_state.index.ntotal == 0:
        raise ValueError("Build the vector database before evaluating retrieval.")

    if not EVALUATION_QUESTIONS_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {EVALUATION_QUESTIONS_PATH}"
        )

    with EVALUATION_QUESTIONS_PATH.open("r", encoding="utf-8") as file:
        evaluation_questions = json.load(file)

    if not isinstance(evaluation_questions, list) or not evaluation_questions:
        raise ValueError("The evaluation JSON must contain a non-empty list.")

    model = get_embedding_model()
    rows = []
    details = []

    for item in evaluation_questions:
        question = str(item.get("question", "")).strip()
        keywords = item.get("relevant_keywords", [])
        if not question or not isinstance(keywords, list) or not keywords:
            raise ValueError(
                "Every evaluation item must contain a question and relevant_keywords list."
            )

        retrieval = retrieve_documents(
            query=question,
            index=st.session_state.index,
            metadata=st.session_state.metadata,
            top_k=top_k,
            model=model,
            similarity_threshold=similarity_threshold
        )

        metric = calculate_keyword_precision(
            retrieval["results"], keywords, top_k
        )

        rows.append({
            "Question": question,
            "Retrieved chunks": metric["retrieved_chunks"],
            "Relevant chunks (keyword match)": metric["relevant_chunks"],
            "Precision@K": metric["precision_at_k"],
            "Embedding time (s)": retrieval.get("embedding_time", 0),
            "Search time (s)": retrieval.get("search_time", 0)
        })
        details.append({
            "question": question,
            "precision": metric["precision_at_k"],
            "chunks": metric["evaluated_chunks"]
        })

    return rows, details


def run_rag_pipeline(question, top_k=5, similarity_threshold=0.30):

    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    if st.session_state.index is None:
        raise ValueError(
            "The vector database is not ready. "
            "Generate embeddings first."
        )

    index = st.session_state.index
    metadata = st.session_state.metadata

    model = get_embedding_model()

    # STAGE 1 + 2: QUERY EMBEDDING AND RETRIEVAL

    retrieval = retrieve_documents(
        query=question,
        index=index,
        metadata=metadata,
        top_k=top_k,
        model=model,
        similarity_threshold=similarity_threshold
    )

    results = retrieval["results"]

    # STAGE 3: CONTEXT CONSTRUCTION

    context_start = time.perf_counter()

    context = build_context(results)

    context_time = time.perf_counter() - context_start

    # STAGE 4: LLM GENERATION
    # Do not call the LLM when the threshold rejects every chunk.

    if not results:
        answer = "I cannot find the answer in the provided documents. " \
                 "No retrieved chunks met the similarity threshold."
        generation_time = 0
        model_name = "Not called — no relevant chunks"
    else:
        generation = generate_answer(
            question=question,
            context=context
        )

        if isinstance(generation, dict):
            answer = generation.get("answer", "")
            generation_time = generation.get(
                "generation_time", 0
            )
            model_name = generation.get(
                "model", "Unknown"
            )
        else:
            answer = str(generation)
            generation_time = 0
            model_name = "Unknown"

    embedding_time = retrieval.get("embedding_time", 0)
    search_time = retrieval.get("search_time", 0)
    retrieval_time = retrieval.get(
        "retrieval_time",
        embedding_time + search_time
    )

    total_time = (
        embedding_time
        + search_time
        + context_time
        + generation_time
    )

    result = {
        "question": question,
        "answer": answer,
        "sources": results,
        "context": context,
        "query_embedding": retrieval["query_embedding"],
        "embedding_time": embedding_time,
        "search_time": search_time,
        "retrieval_time": retrieval_time,
        "context_time": context_time,
        "generation_time": generation_time,
        "total_time": total_time,
        "model": model_name,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold
    }

    st.session_state.last_simulation = result

    experiment = {
        "experiment_id": len(st.session_state.query_history) + 1,
        "date_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "question": question,
        "top_k": top_k,
        "similarity_threshold": similarity_threshold,
        "retrieved_chunks": len(results),
        "max_similarity": (
            max((item.get("similarity", 0) for item in results), default=None)
        ),
        "model": model_name,
        "embedding_time": embedding_time,
        "search_time": search_time,
        "retrieval_time": retrieval_time,
        "context_time": context_time,
        "generation_time": generation_time,
        "total_time": total_time,
        "answer": answer
    }

    st.session_state.query_history.append(experiment)
    save_experiment_history()

    return result


def show_sources(sources):

    if not sources:
        st.info("No sources were retrieved.")
        return

    for source in sources:

        sim_val = float(source["similarity"])
        with st.expander(
            f"Rank #{source.get('rank', '?')}  ·  "
            f"{source['document_name']}  ·  "
            f"Similarity: {sim_val:.4f}"
        ):
            st.progress(min(max(sim_val, 0.0), 1.0))
            st.write(source["text"])

            st.caption(
                f"Chunk index: {source['chunk_index']}  |  "
                f"Characters: {source['character_count']:,}"
            )


def show_pipeline_metrics(result):

    st.subheader("Pipeline execution time")

    columns = st.columns(5)

    columns[0].metric(
        "Query embedding",
        format_time(result["embedding_time"])
    )

    columns[1].metric(
        "Similarity search",
        format_time(result["search_time"])
    )

    columns[2].metric(
        "Context construction",
        format_time(result["context_time"])
    )

    columns[3].metric(
        "LLM generation",
        format_time(result["generation_time"])
    )

    columns[4].metric(
        "Total time",
        format_time(result["total_time"])
    )

    chart_data = pd.DataFrame({
        "Stage": [
            "Query embedding",
            "Similarity search",
            "Context construction",
            "LLM generation"
        ],
        "Time (seconds)": [
            result["embedding_time"],
            result["search_time"],
            result["context_time"],
            result["generation_time"]
        ]
    })

    fig = px.bar(
        chart_data,
        x="Stage",
        y="Time (seconds)",
        title="Execution time by RAG stage",
        text_auto=".4f"
    )
    fig = apply_blue_tech_plotly_theme(fig)

    st.plotly_chart(fig, use_container_width=True)


def show_retrieval_table(results):

    if not results:
        st.info("No retrieval results.")
        return

    rows = []

    for result in results:

        rows.append({
            "Rank": result.get("rank"),
            "Document": result["document_name"],
            "Chunk": result["chunk_index"],
            "Similarity": round(result["similarity"], 4),
            "Characters": result["character_count"]
        })

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


def show_all_similarity_scores(result):

    index = st.session_state.index

    if index is None or index.ntotal == 0:
        return

    query_vector = np.asarray(
        result["query_embedding"],
        dtype=np.float32
    ).reshape(1, -1).copy()

    faiss.normalize_L2(query_vector)

    scores, indices = index.search(
        query_vector,
        index.ntotal
    )

    rows = []

    selected_chunk_ids = {
        source["chunk_id"]
        for source in result["sources"]
    }
    threshold = float(result.get("similarity_threshold", 0.0))

    for score, position in zip(scores[0], indices[0]):

        if position < 0:
            continue

        item = st.session_state.metadata[int(position)]
        score_val = float(score)
        in_topk = item["chunk_id"] in selected_chunk_ids
        status_label = (
            "Accepted (Top-K & Threshold)"
            if in_topk
            else ("Below Threshold" if score_val < threshold else "Not Selected in Top-K")
        )

        rows.append({
            "Document": item["document_name"],
            "Chunk": item["chunk_index"],
            "Similarity score": round(score_val, 4),
            "Selected in Top-K": "Yes" if in_topk else "No",
            "Status": status_label
        })

    st.subheader("Similarity scores for all chunks")

    st.caption(
        "The table shows how similar every stored chunk is "
        "to the question. Top-K selects the initial candidates; "
        "the similarity threshold filters out weaker matches "
        "before context construction."
    )

    st.dataframe(
        pd.DataFrame(rows),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 5. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    """
    <div class="bt-brand-box">
        <div style="display:flex; align-items:center; gap:0.65rem;">
            <svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect width="32" height="32" rx="8" fill="#111C33" stroke="#3B82F6" stroke-width="1.4"/>
                <path d="M9 11.5H23M9 16H19M9 20.5H15.5" stroke="#3B82F6" stroke-width="2" stroke-linecap="round"/>
                <circle cx="22.5" cy="20.5" r="3" fill="#06B6D4"/>
            </svg>
            <div>
                <div class="bt-brand-name">RAG Simulation</div>
                <div class="bt-brand-sub">Intelligent Document Retrieval &amp; Analysis</div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

pages = [
    "Dashboard",
    "Document Management",
    "Chunking Simulation",
    "Embedding Generation",
    "Vector Database",
    "Advanced Retrieval",
    "RAG Pipeline Simulation",
    "Chat Interface",
    "Performance Evaluation"
]

PAGE_LABELS = {
    "Dashboard": "◈  Dashboard",
    "Document Management": "📄  Document Management",
    "Chunking Simulation": "✂️  Chunking Simulation",
    "Embedding Generation": "🧬  Embedding Generation",
    "Vector Database": "🗄️  Vector Database",
    "Advanced Retrieval": "🔎  Advanced Retrieval",
    "RAG Pipeline Simulation": "⚙️  RAG Pipeline Simulation",
    "Chat Interface": "💬  Chat Interface",
    "Performance Evaluation": "📈  Performance Evaluation"
}

selected_page = st.sidebar.selectbox(
    "Navigation",
    pages,
    format_func=lambda page: PAGE_LABELS.get(page, page)
)

st.sidebar.divider()

st.sidebar.subheader("System status")

st.sidebar.metric(
    "Documents",
    get_document_count()
)

st.sidebar.metric(
    "Text chunks",
    get_chunk_count()
)

database_ready = (
    st.session_state.index is not None
    and st.session_state.index.ntotal > 0
)

status_badge_html = (
    '<span class="bt-status-pill bt-status-ready"><span class="bt-dot-ready"></span>Ready</span>'
    if database_ready
    else '<span class="bt-status-pill bt-status-off"><span class="bt-dot-off"></span>Not ready</span>'
)

st.sidebar.markdown(
    f"""
    <div class="bt-card" style="padding:0.75rem 0.9rem; margin-top:0.5rem;">
        <div class="bt-info-row">
            <span class="bt-info-label">Vector database</span>
            <span>{status_badge_html}</span>
        </div>
        <div class="bt-info-row">
            <span class="bt-info-label">Embedding model</span>
            <span class="bt-info-val">{html.escape(str(MODEL_NAME).split('/')[-1])}</span>
        </div>
        <div class="bt-info-row">
            <span class="bt-info-label">LLM</span>
            <span class="bt-info-val">qwen2.5:3b</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)


# ============================================================
# PAGE 1: DASHBOARD
# ============================================================

if selected_page == "Dashboard":

    render_page_header(
        kicker="System Overview",
        title="RAG Simulation System",
        subtitle=(
            "Welcome to the Retrieval-Augmented Generation simulation system. "
            "Inspect how documents are processed, converted into vectors, retrieved, "
            "and used by a language model to generate answers."
        ),
        index_ready=database_ready
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Documents",
        get_document_count()
    )

    col2.metric(
        "Total chunks",
        get_chunk_count()
    )

    col3.metric(
        "Total characters",
        f"{get_total_characters():,}"
    )

    col4.metric(
        "Vector database",
        "Ready" if database_ready else "Not ready"
    )

    st.divider()

    st.subheader("RAG architecture")

    stages = [
        ("1", "Document ingestion", "Upload PDF, TXT or DOCX documents."),
        ("2", "Text extraction", "Extract readable text from documents."),
        ("3", "Chunking", "Divide text into smaller overlapping pieces."),
        ("4", "Embedding generation", "Convert chunks into numerical vectors."),
        ("5", "Vector database", "Store vectors using FAISS."),
        ("6", "Retrieval", "Find the most relevant chunks."),
        ("7", "Context construction", "Combine retrieved chunks."),
        ("8", "LLM generation", "Generate an answer using Ollama.")
    ]

    for row_idx in range(0, len(stages), 4):
        row_cols = st.columns(4)
        for col, (number, name, description) in zip(row_cols, stages[row_idx:row_idx + 4]):
            with col:
                st.markdown(
                    f"""
                    <div class="bt-card" style="margin-bottom:0.85rem;">
                        <div class="bt-stage-tag">STAGE 0{html.escape(number)}</div>
                        <div class="bt-stage-name">{html.escape(name)}</div>
                        <div class="bt-stage-text">{html.escape(description)}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

    st.divider()

    st.subheader("How to use the application")

    st.markdown("""
1. Upload documents in **Document Management**.
2. Explore how documents are divided in **Chunking Simulation**.
3. Generate embeddings in **Embedding Generation**.
4. Inspect the FAISS index in **Vector Database**.
5. Test Top-K retrieval in **Advanced Retrieval**.
6. Observe the complete process in **RAG Pipeline Simulation**.
7. Ask questions in **Chat Interface**.
8. Compare execution times in **Performance Evaluation**.
    """)


# ============================================================
# PAGE 2: DOCUMENT MANAGEMENT
# ============================================================

elif selected_page == "Document Management":

    render_page_header(
        kicker="Data Ingestion",
        title="Document Management",
        subtitle="Upload documents and extract their text before processing them through the RAG system.",
        index_ready=database_ready
    )

    uploaded_files = st.file_uploader(
        "Upload PDF, TXT or DOCX documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True
    )

    if st.button(
        "Process uploaded documents",
        type="primary"
    ):

        if not uploaded_files:

            st.warning("Please upload at least one document.")

        else:

            added = 0
            skipped = 0

            progress = st.progress(0)

            for i, uploaded_file in enumerate(uploaded_files):

                file_bytes = uploaded_file.getvalue()

                file_hash = hashlib.sha256(
                    file_bytes
                ).hexdigest()

                already_exists = any(
                    document.get("file_hash") == file_hash
                    for document in st.session_state.documents.values()
                )

                if already_exists:
                    skipped += 1
                    progress.progress(
                        (i + 1) / len(uploaded_files)
                    )
                    continue

                try:

                    extracted_text = extract_document(
                        uploaded_file.name,
                        file_bytes
                    )

                    document_id = str(uuid.uuid4())

                    chunks = chunk_text(
                        text=extracted_text,
                        document_id=document_id,
                        document_name=uploaded_file.name,
                        chunk_size=st.session_state.chunk_size,
                        overlap=st.session_state.chunk_overlap
                    )

                    safe_filename = (
                        f"{document_id}_{Path(uploaded_file.name).name}"
                    )

                    file_path = UPLOAD_DIR / safe_filename

                    file_path.write_bytes(file_bytes)

                    st.session_state.documents[document_id] = {
                        "document_id": document_id,
                        "filename": uploaded_file.name,
                        "text": extracted_text,
                        "chunks": chunks,
                        "file_path": str(file_path),
                        "file_hash": file_hash,
                        "size": len(file_bytes)
                    }

                    added += 1

                except Exception as error:

                    st.error(
                        f"Error processing {uploaded_file.name}: {error}"
                    )

                progress.progress(
                    (i + 1) / len(uploaded_files)
                )

            refresh_all_chunks()

            if added > 0:
                invalidate_vector_store()

            st.success(
                f"{added} document(s) processed successfully."
            )

            if skipped:
                st.info(
                    f"{skipped} duplicate document(s) skipped."
                )

    st.divider()

    st.subheader("Uploaded documents")

    if not st.session_state.documents:

        st.info("No documents have been uploaded yet.")

    else:

        for document_id, document in list(
            st.session_state.documents.items()
        ):

            with st.expander(
                f"{document['filename']}  ·  "
                f"{len(document['chunks'])} chunks  ·  "
                f"{document['size']:,} bytes"
            ):

                m_col1, m_col2, m_col3 = st.columns(3)
                m_col1.metric("File size", f"{document['size']:,} bytes")
                m_col2.metric("Extracted characters", f"{len(document['text']):,}")
                m_col3.metric("Number of chunks", len(document["chunks"]))

                st.text_area(
                    "Extracted text preview",
                    document["text"][:3000],
                    height=180,
                    key=f"preview_{document_id}"
                )

                if st.button(
                    "Delete document",
                    key=f"delete_{document_id}"
                ):

                    file_path = Path(document["file_path"])

                    if file_path.exists():
                        file_path.unlink()

                    del st.session_state.documents[document_id]

                    refresh_all_chunks()
                    invalidate_vector_store()

                    st.rerun()


# ============================================================
# PAGE 3: CHUNKING SIMULATION
# ============================================================

elif selected_page == "Chunking Simulation":

    render_page_header(
        kicker="Segmentation & Overlap",
        title="Text Chunking Simulation",
        subtitle="Chunking divides a long document into smaller text segments. Chunk size and overlap influence retrieval.",
        index_ready=database_ready
    )

    if not st.session_state.documents:

        st.warning(
            "Upload documents first using Document Management."
        )

    else:

        st.subheader("Chunking parameters")

        col1, col2 = st.columns(2)

        with col1:

            chunk_size = st.slider(
                "Chunk size (characters)",
                min_value=100,
                max_value=2000,
                value=st.session_state.chunk_size,
                step=100
            )

        with col2:

            chunk_overlap = st.slider(
                "Chunk overlap (characters)",
                min_value=0,
                max_value=min(500, chunk_size - 1),
                value=min(
                    st.session_state.chunk_overlap,
                    chunk_size - 1
                ),
                step=25
            )

        st.info(
            f"Current configuration: {chunk_size} characters "
            f"per chunk and {chunk_overlap} characters overlap."
        )

        if st.button(
            "Apply chunking configuration",
            type="primary"
        ):

            st.session_state.chunk_size = chunk_size
            st.session_state.chunk_overlap = chunk_overlap

            for document in st.session_state.documents.values():

                document["chunks"] = chunk_text(
                    text=document["text"],
                    document_id=document["document_id"],
                    document_name=document["filename"],
                    chunk_size=chunk_size,
                    overlap=chunk_overlap
                )

            refresh_all_chunks()
            invalidate_vector_store()

            st.success("Chunking completed.")

        st.divider()

        st.subheader("Chunking results")

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Documents",
            get_document_count()
        )

        col2.metric(
            "Total chunks",
            get_chunk_count()
        )

        col3.metric(
            "Average chunk size",
            (
                round(
                    np.mean([
                        chunk["character_count"]
                        for chunk in st.session_state.chunks
                    ])
                )
                if st.session_state.chunks
                else 0
            )
        )

        if st.session_state.chunks:

            selected_document = st.selectbox(
                "Select a document",
                list(st.session_state.documents.keys()),
                format_func=lambda document_id: (
                    st.session_state.documents[document_id]["filename"]
                )
            )

            selected_chunks = st.session_state.documents[
                selected_document
            ]["chunks"]

            st.write(
                f"Number of chunks: **{len(selected_chunks)}**"
            )

            for chunk in selected_chunks:

                with st.expander(
                    f"Chunk {chunk['chunk_index'] + 1}  ·  "
                    f"{chunk['character_count']} characters"
                ):

                    st.write(chunk["text"])

                    st.caption(
                        f"Start: {chunk['start_char']} | "
                        f"End: {chunk['end_char']}"
                    )


# ============================================================
# PAGE 4: EMBEDDING GENERATION
# ============================================================

elif selected_page == "Embedding Generation":

    render_page_header(
        kicker="Dense Vectorization",
        title="Embedding Generation",
        subtitle="Embeddings convert text into numerical vectors. These vectors allow the system to compare semantic meaning.",
        index_ready=database_ready
    )

    st.info(
        f"Embedding model: {MODEL_NAME}"
    )

    if not st.session_state.chunks:

        st.warning(
            "There are no chunks to embed. Upload documents first."
        )

    else:

        st.metric(
            "Chunks ready for embedding",
            get_chunk_count()
        )

        if st.button(
            "Generate embeddings and build vector database",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Loading embedding model and generating vectors..."
                ):

                    start_time = time.perf_counter()

                    model = get_embedding_model()

                    texts = [
                        chunk["text"]
                        for chunk in st.session_state.chunks
                    ]

                    embeddings = generate_embeddings(
                        model,
                        texts
                    )

                    index, metadata = create_faiss_index(
                        embeddings,
                        st.session_state.chunks
                    )

                    save_vector_store(
                        index,
                        metadata
                    )

                    st.session_state.index = index
                    st.session_state.metadata = metadata

                    elapsed = (
                        time.perf_counter() - start_time
                    )

                    st.session_state.embedding_generation_time = elapsed

                st.success(
                    "Embeddings generated and FAISS database created."
                )

                m1, m2, m3 = st.columns(3)
                m1.metric(
                    "Generation time",
                    format_time(elapsed)
                )

                m2.metric(
                    "Vector dimension",
                    embeddings.shape[1]
                )

                m3.metric(
                    "Generated vectors",
                    embeddings.shape[0]
                )

            except Exception as error:

                st.error(
                    f"Embedding generation failed: {error}"
                )

        if st.session_state.index is not None:

            st.divider()

            st.subheader("Embedding information")

            st.markdown(
                f"""
                <div class="bt-card">
                    <div class="bt-info-row">
                        <span class="bt-info-label">Vector count</span>
                        <span class="bt-info-val">{st.session_state.index.ntotal}</span>
                    </div>
                    <div class="bt-info-row">
                        <span class="bt-info-label">Vector dimension</span>
                        <span class="bt-info-val">{st.session_state.index.d}</span>
                    </div>
                    <div class="bt-info-row">
                        <span class="bt-info-label">Similarity method</span>
                        <span class="bt-info-val">Cosine similarity (normalized inner product)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )


# ============================================================
# PAGE 5: VECTOR DATABASE
# ============================================================

elif selected_page == "Vector Database":

    render_page_header(
        kicker="Vector Index Store",
        title="FAISS Vector Database",
        subtitle="FAISS stores the document embeddings and allows efficient similarity searches.",
        index_ready=database_ready
    )

    if st.button("Load saved vector database"):

        try:

            index, metadata = load_vector_store()

            st.session_state.index = index
            st.session_state.metadata = metadata

            st.success("Vector database loaded successfully.")

        except Exception as error:

            st.error(str(error))

    index = st.session_state.index

    if index is None:

        st.warning(
            "The vector database is not loaded. "
            "Generate embeddings or load the saved database."
        )

    else:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Stored vectors",
            index.ntotal
        )

        col2.metric(
            "Vector dimension",
            index.d
        )

        col3.metric(
            "Index type",
            type(index).__name__
        )

        st.divider()

        st.subheader("Database files")

        st.markdown(
            f"""
            <div class="bt-card">
                <div class="bt-info-row">
                    <span class="bt-info-label">FAISS index</span>
                    <span class="bt-info-val">{html.escape(str(INDEX_PATH))}</span>
                </div>
                <div class="bt-info-row">
                    <span class="bt-info-label">Metadata file</span>
                    <span class="bt-info-val">{html.escape(str(METADATA_PATH))}</span>
                </div>
                <div class="bt-info-row">
                    <span class="bt-info-label">Metadata entries</span>
                    <span class="bt-info-val">{len(st.session_state.metadata)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )

        if st.session_state.metadata:

            st.subheader("Stored chunk metadata")

            metadata_table = []

            for item in st.session_state.metadata:

                metadata_table.append({
                    "Document": item["document_name"],
                    "Chunk": item["chunk_index"],
                    "Characters": item["character_count"],
                    "Chunk ID": item["chunk_id"]
                })

            st.dataframe(
                pd.DataFrame(metadata_table),
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# PAGE 6: ADVANCED RETRIEVAL
# ============================================================

elif selected_page == "Advanced Retrieval":

    render_page_header(
        kicker="Similarity Search",
        title="Advanced Retrieval Simulation",
        subtitle="Test how the retriever finds the most relevant chunks for a user query.",
        index_ready=database_ready
    )

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database first."
        )

    else:

        question = st.text_area(
            "Enter your query",
            placeholder="Example: What is artificial intelligence?"
        )

        r_col1, r_col2 = st.columns(2)
        with r_col1:
            top_k = st.slider(
                "Top-K",
                min_value=1,
                max_value=min(
                    10,
                    st.session_state.index.ntotal
                ),
                value=min(
                    3,
                    st.session_state.index.ntotal
                )
            )
        with r_col2:
            similarity_threshold = st.slider(
                "Similarity threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.30,
                step=0.05,
                help="Chunks below this similarity score are rejected."
            )

        if st.button(
            "Run retrieval",
            type="primary"
        ):

            try:

                with st.spinner("Searching the vector database..."):

                    retrieval = retrieve_documents(
                        query=question,
                        index=st.session_state.index,
                        metadata=st.session_state.metadata,
                        top_k=top_k,
                        model=get_embedding_model(),
                        similarity_threshold=similarity_threshold
                    )

                st.success("Retrieval completed.")
                st.write(
                    f"Similarity threshold: **{similarity_threshold:.2f}**"
                )
                st.write(
                    f"Chunks accepted: **{retrieval['retrieved_count']}** "
                    f"out of Top-{top_k} candidates."
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Query embedding",
                    format_time(retrieval["embedding_time"])
                )

                col2.metric(
                    "Similarity search",
                    format_time(retrieval["search_time"])
                )

                col3.metric(
                    "Total retrieval time",
                    format_time(retrieval["retrieval_time"])
                )

                st.subheader("Retrieved chunks")

                show_retrieval_table(retrieval["results"])

                show_sources(retrieval["results"])

            except Exception as error:

                st.error(str(error))


# ============================================================
# PAGE 7: RAG PIPELINE SIMULATION
# ============================================================

elif selected_page == "RAG Pipeline Simulation":

    render_page_header(
        kicker="End-to-End Trace",
        title="Complete RAG Pipeline Simulation",
        subtitle="This page simulates the complete RAG process, from query embedding to final answer generation.",
        index_ready=database_ready
    )

    st.markdown("""
**Pipeline stages**

1. User submits a question.
2. The question is converted into an embedding.
3. FAISS searches for similar document vectors.
4. The Top-K candidate chunks are selected.
5. A similarity threshold filters weak matches.
6. Accepted chunks are combined into context.
7. The LLM generates an answer using that context.
    """)

    st.divider()

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database before running "
            "the simulation."
        )

    else:

        question = st.text_area(
            "Simulation question",
            placeholder="Ask a question about your uploaded documents."
        )

        s_col1, s_col2 = st.columns(2)
        with s_col1:
            top_k = st.slider(
                "Number of retrieved chunks (Top-K)",
                min_value=1,
                max_value=min(
                    10,
                    st.session_state.index.ntotal
                ),
                value=min(
                    3,
                    st.session_state.index.ntotal
                ),
                key="simulation_top_k"
            )
        with s_col2:
            similarity_threshold = st.slider(
                "Similarity threshold",
                min_value=0.0,
                max_value=1.0,
                value=0.30,
                step=0.05,
                key="simulation_similarity_threshold",
                help="Chunks below this similarity score are rejected before context construction."
            )

        if st.button(
            "▶ Run RAG simulation",
            type="primary"
        ):

            try:

                with st.spinner(
                    "Executing the RAG pipeline..."
                ):

                    result = run_rag_pipeline(
                        question,
                        top_k,
                        similarity_threshold
                    )

                st.success("RAG simulation completed.")

                st.divider()

                st.subheader("Stage 1 — Query")

                st.write(result["question"])

                st.subheader("Stage 2 — Query embedding")

                st.write(
                    f"Embedding dimension: "
                    f"{len(result['query_embedding'])}"
                )

                st.write(
                    f"Execution time: "
                    f"{format_time(result['embedding_time'])}"
                )

                st.subheader("Stage 3 — Similarity search")

                st.write(
                    f"Search time: "
                    f"{format_time(result['search_time'])}"
                )

                st.write(
                    f"Similarity threshold: "
                    f"{result['similarity_threshold']:.2f}"
                )

                st.write(
                    f"Number of retrieved chunks: "
                    f"{len(result['sources'])}"
                )

                show_retrieval_table(result["sources"])

                show_all_similarity_scores(result)

                st.subheader("Stage 4 — Context construction")

                st.write(
                    f"Context construction time: "
                    f"{format_time(result['context_time'])}"
                )

                st.text_area(
                    "Context sent to the LLM",
                    result["context"],
                    height=250,
                    disabled=True
                )

                st.subheader("Stage 5 — LLM generation")

                st.write(
                    f"Model: {result['model']}"
                )

                st.write(
                    f"Generation time: "
                    f"{format_time(result['generation_time'])}"
                )

                st.markdown("### Generated answer")

                st.markdown(
                    f'<div class="bt-answer-box">{html.escape(result["answer"]).replace(chr(10), "<br>")}</div>',
                    unsafe_allow_html=True
                )

                st.divider()

                show_pipeline_metrics(result)

                st.subheader("Retrieved source documents")

                show_sources(result["sources"])

            except Exception as error:

                st.error(
                    f"Pipeline simulation failed: {error}"
                )


# ============================================================
# PAGE 8: CHAT INTERFACE
# ============================================================

elif selected_page == "Chat Interface":

    render_page_header(
        kicker="Conversational AI",
        title="RAG Chat Interface",
        subtitle="Ask questions about your uploaded documents. The system retrieves relevant information before generating an answer.",
        index_ready=database_ready
    )

    if st.session_state.index is None:

        st.warning(
            "Build or load the vector database first."
        )

    else:

        c_top1, c_top2 = st.columns([4, 1])
        with c_top1:
            top_k = st.slider(
                "Number of context chunks (Top-K)",
                min_value=1,
                max_value=min(
                    10,
                    st.session_state.index.ntotal
                ),
                value=min(
                    3,
                    st.session_state.index.ntotal
                ),
                key="chat_top_k"
            )
        with c_top2:
            st.markdown("<div style='height:1.6rem;'></div>", unsafe_allow_html=True)
            if st.button("Clear chat history", use_container_width=True):
                st.session_state.chat_history = []
                st.rerun()

        if not st.session_state.chat_history:
            st.markdown(
                """
                <div class="bt-card" style="text-align:center; padding:1.75rem 1.25rem; margin-bottom:1rem;">
                    <div class="bt-stage-tag">READY FOR QUERIES</div>
                    <div class="bt-stage-name">Ask anything about your indexed documents</div>
                    <div class="bt-stage-text">Responses include total execution latency and expandable source passages with similarity scores.</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        for message in st.session_state.chat_history:

            with st.chat_message(message["role"]):

                st.markdown(message["content"])

                if message["role"] == "assistant":

                    st.caption(
                        f"Response time: "
                        f"{format_time(message['total_time'])}"
                    )

        user_question = st.chat_input(
            "Ask a question about your documents..."
        )

        if user_question:

            st.session_state.chat_history.append({
                "role": "user",
                "content": user_question
            })

            with st.chat_message("user"):
                st.markdown(user_question)

            with st.chat_message("assistant"):

                try:

                    with st.spinner("Thinking..."):

                        result = run_rag_pipeline(
                            user_question,
                            top_k
                        )

                    st.markdown(result["answer"])

                    st.caption(
                        f"Response time: "
                        f"{format_time(result['total_time'])}"
                    )

                    with st.expander("Retrieved sources"):

                        show_sources(result["sources"])

                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": result["answer"],
                        "total_time": result["total_time"]
                    })

                except Exception as error:

                    st.error(str(error))


# ============================================================
# PAGE 9: PERFORMANCE EVALUATION
# ============================================================

elif selected_page == "Performance Evaluation":

    render_page_header(
        kicker="Telemetry & Benchmarks",
        title="Performance Evaluation",
        subtitle="Review saved RAG experiments and compare retrieval settings, answer generation time, and the number of retrieved chunks.",
        index_ready=database_ready
    )

    history = st.session_state.query_history

    if not history:
        st.info(
            "No experiments have been recorded yet. Run a query in "
            "RAG Pipeline Simulation or Chat Interface."
        )
    else:
        df = pd.DataFrame(history)

        # Keep older CSV records compatible with the current table.
        defaults = {
            "experiment_id": None,
            "date_time": "",
            "retrieved_chunks": 0,
            "max_similarity": None,
            "model": "Unknown",
            "answer": ""
        }
        for column, default_value in defaults.items():
            if column not in df.columns:
                df[column] = default_value

        numeric_columns = [
            "embedding_time", "search_time", "retrieval_time",
            "context_time", "generation_time", "total_time",
            "top_k", "similarity_threshold", "retrieved_chunks"
        ]
        for column in numeric_columns:
            if column in df.columns:
                df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

        st.subheader("Overall statistics")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Experiments", len(df))
        col2.metric("Average total time", format_time(df["total_time"].mean()))
        col3.metric("Average retrieval time", format_time(df["retrieval_time"].mean()))
        col4.metric("Average retrieved chunks", f"{df['retrieved_chunks'].mean():.2f}")

        st.divider()
        st.subheader("Saved experiment history")

        visible_columns = [
            "experiment_id", "date_time", "question", "top_k",
            "similarity_threshold", "retrieved_chunks", "max_similarity",
            "model", "embedding_time", "search_time", "context_time",
            "generation_time", "total_time"
        ]
        visible_columns = [column for column in visible_columns if column in df.columns]
        display_df = df[visible_columns].copy()

        for column in [
            "embedding_time", "search_time", "retrieval_time",
            "context_time", "generation_time", "total_time", "max_similarity"
        ]:
            if column in display_df.columns:
                display_df[column] = display_df[column].round(4)

        st.dataframe(display_df, use_container_width=True, hide_index=True)

        csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "⬇ Download experiment history (CSV)",
            data=csv_bytes,
            file_name="rag_experiment_history.csv",
            mime="text/csv"
        )

        st.divider()
        st.subheader("Execution time by pipeline stage")
        timing_df = pd.DataFrame({
            "Stage": [
                "Query embedding", "Similarity search",
                "Context construction", "LLM generation"
            ],
            "Average time (seconds)": [
                df["embedding_time"].mean(),
                df["search_time"].mean(),
                df["context_time"].mean(),
                df["generation_time"].mean()
            ]
        })
        fig = px.bar(
            timing_df, x="Stage", y="Average time (seconds)",
            title="Average execution time by RAG stage", text_auto=".4f"
        )
        fig = apply_blue_tech_plotly_theme(fig)
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Total execution time per experiment")
        plot_df = df.copy()
        plot_df["Experiment"] = plot_df["experiment_id"].fillna(
            pd.Series(range(1, len(plot_df) + 1), index=plot_df.index)
        ).astype(str)
        fig2 = px.line(
            plot_df, x="Experiment", y="total_time", markers=True,
            title="RAG total execution time",
            labels={"total_time": "Total time (seconds)"}
        )
        fig2 = apply_blue_tech_plotly_theme(fig2)
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Effect of similarity threshold")
        threshold_df = (
            df.groupby("similarity_threshold", as_index=False)
            .agg(
                average_retrieved_chunks=("retrieved_chunks", "mean"),
                average_total_time=("total_time", "mean")
            )
            .sort_values("similarity_threshold")
        )
        fig3 = px.bar(
            threshold_df, x="similarity_threshold",
            y="average_retrieved_chunks",
            title="Average number of retrieved chunks by threshold",
            labels={
                "similarity_threshold": "Similarity threshold",
                "average_retrieved_chunks": "Average retrieved chunks"
            }, text_auto=".2f"
        )
        fig3 = apply_blue_tech_plotly_theme(fig3)
        st.plotly_chart(fig3, use_container_width=True)

        st.subheader("Experiment answers")
        for _, row in df.iterrows():
            label = (
                f"Experiment {row.get('experiment_id', '')} — "
                f"{str(row.get('question', ''))[:90]}"
            )
            with st.expander(label):
                st.write("**Threshold:**", row.get("similarity_threshold", "N/A"))
                st.write("**Retrieved chunks:**", row.get("retrieved_chunks", "N/A"))
                st.write("**Model:**", row.get("model", "Unknown"))
                st.write("**Answer:**")
                st.write(row.get("answer", ""))

        st.caption(
            "These measurements describe execution and retrieval behavior. "
            "They do not automatically establish answer accuracy, precision, "
            "or recall; those require labeled evaluation questions and expected answers."
        )

        if st.button("🗑 Clear experiment history", type="secondary"):
            st.session_state.query_history = []
            st.session_state.last_simulation = None
            if EXPERIMENTS_PATH.exists():
                EXPERIMENTS_PATH.unlink()
            st.success("Experiment history cleared.")
            st.rerun()

    # Retrieval quality evaluation using the project's JSON benchmark.
    st.divider()
    st.subheader("Retrieval quality evaluation")
    st.write(
        "Run the questions in evaluation_questions.json against the FAISS index. "
        "A retrieved chunk is provisionally labelled relevant when it contains "
        "at least one expected keyword."
    )
    st.warning(
        "This is an approximate keyword-based Precision@K. For a rigorous "
        "evaluation, manually label relevant chunks and calculate metrics "
        "from those labels."
    )

    eval_col1, eval_col2 = st.columns(2)
    with eval_col1:
        evaluation_top_k = st.number_input(
            "Evaluation Top-K", min_value=1, max_value=20, value=5, step=1
        )
    with eval_col2:
        evaluation_threshold = st.slider(
            "Evaluation similarity threshold",
            min_value=0.0, max_value=1.0, value=0.20, step=0.05
        )

    if st.button("Run retrieval quality evaluation", type="primary"):
        try:
            with st.spinner("Evaluating retrieval questions..."):
                evaluation_rows, evaluation_details = run_retrieval_evaluation(
                    top_k=int(evaluation_top_k),
                    similarity_threshold=float(evaluation_threshold)
                )
            st.session_state.retrieval_evaluation_results = {
                "rows": evaluation_rows,
                "details": evaluation_details,
                "top_k": int(evaluation_top_k),
                "threshold": float(evaluation_threshold)
            }
            st.success("Retrieval evaluation completed.")
        except Exception as error:
            st.error(f"Evaluation failed: {error}")

    saved_evaluation = st.session_state.retrieval_evaluation_results
    if saved_evaluation:
        evaluation_df = pd.DataFrame(saved_evaluation["rows"])
        average_precision = evaluation_df["Precision@K"].mean()

        metric_col1, metric_col2, metric_col3 = st.columns(3)
        metric_col1.metric("Evaluation questions", len(evaluation_df))
        metric_col2.metric("Average Precision@K", f"{average_precision:.3f}")
        metric_col3.metric(
            "Top-K / Threshold",
            f"{saved_evaluation['top_k']} / {saved_evaluation['threshold']:.2f}"
        )

        st.dataframe(
            evaluation_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        precision_chart = px.bar(
            evaluation_df,
            x="Question",
            y="Precision@K",
            title="Keyword-based Precision@K by evaluation question",
            range_y=[0, 1],
            text_auto=".3f"
        )
        precision_chart = apply_blue_tech_plotly_theme(precision_chart)
        st.plotly_chart(precision_chart, use_container_width=True)

        with st.expander("Inspect chunk-level keyword matches"):
            for detail in saved_evaluation["details"]:
                st.markdown(f"**{detail['question']}**")
                if not detail["chunks"]:
                    st.write("No chunks were retrieved.")
                else:
                    st.dataframe(
                        pd.DataFrame(detail["chunks"]),
                        use_container_width=True,
                        hide_index=True
                    )

        evaluation_csv = evaluation_df.to_csv(index=False).encode("utf-8-sig")
        st.download_button(
            "Download retrieval evaluation (CSV)",
            data=evaluation_csv,
            file_name="rag_retrieval_evaluation.csv",
            mime="text/csv"
        )


# ============================================================
# FOOTER & SMALL CORNER THEME TOGGLE
# ============================================================

st.sidebar.divider()

footer_left, footer_right = st.sidebar.columns([6, 1], vertical_alignment="center")
with footer_left:
    st.caption("RAG Simulation · FAISS + Ollama")
with footer_right:
    st.markdown('<div class="corner-theme-btn">', unsafe_allow_html=True)
    is_dark = st.session_state.theme_mode == "dark"
    if st.button(
        "☀️" if is_dark else "🌙",
        key="theme_toggle_btn",
        help="Switch to Light Mode" if is_dark else "Switch to Dark Mode"
    ):
        st.session_state.theme_mode = "light" if is_dark else "dark"
        st.rerun()
    st.markdown('</div>', unsafe_allow_html=True)
"""Streamlit application shell for the API-backed SentimentAI dashboard."""

import streamlit as st

from sentiment_ai.dashboard.components.api_client import get_json
from sentiment_ai.dashboard.views.batch_analysis import render as render_batch
from sentiment_ai.dashboard.views.home import render as render_home
from sentiment_ai.dashboard.views.model_performance import render as render_performance
from sentiment_ai.dashboard.views.single_prediction import render as render_single

st.set_page_config(page_title="SentimentAI", page_icon="◉", layout="wide")

PAGES = {
    "Home": render_home,
    "Single Prediction": render_single,
    "Batch Analysis": render_batch,
    "Model Performance": render_performance,
}
PAGE_ICONS = {
    "Home": "⌂",
    "Single Prediction": "✳",
    "Batch Analysis": "▤",
    "Model Performance": "▥",
}

st.markdown(
    """
    <style>
      .stApp { background: #f5f7f8; }
      [data-testid="stMainBlockContainer"] {
        max-width: 1180px;
        padding-top: 2rem;
        padding-bottom: 3rem;
      }
      [data-testid="stSidebar"] {
        background: #fff;
        border-right: 1px solid #e6ebed;
      }
      [data-testid="stSidebarContent"] { padding: 1.25rem 1rem; }
      .sa-brand { display:flex; align-items:center; gap:.7rem; margin:.25rem 0 1.8rem; }
      .sa-mark {
        display:flex; width:2.45rem; height:2.45rem; align-items:center;
        justify-content:center; border-radius:.8rem; color:white;
        background:#087f73; font-weight:800; font-size:1.05rem;
      }
      .sa-name { color:#172b2a; font-size:1.08rem; font-weight:750; line-height:1.15; }
      .sa-tagline { color:#72817f; font-size:.76rem; margin-top:.2rem; }
      [data-testid="stSidebar"] [data-testid="stRadio"] > label {
        color:#73817f; font-size:.7rem; font-weight:700;
        letter-spacing:.12em; text-transform:uppercase; margin-bottom:.65rem;
      }
      [data-testid="stSidebar"] [role="radiogroup"] { gap:.35rem; }
      [data-testid="stSidebar"] [role="radiogroup"] label {
        padding:.58rem .7rem; border-radius:.7rem; transition:background .15s ease;
      }
      [data-testid="stSidebar"] [role="radiogroup"] label:hover { background:#f0f6f5; }
      [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background:#e8f4f1; color:#075f57; font-weight:650;
      }
      [data-testid="stSidebar"] [role="radiogroup"] label p { font-size:.9rem; }
      .sa-service {
        margin-top:1.4rem; padding:.85rem .9rem; border:1px solid #e7edeb;
        border-radius:.8rem; background:#fafcfb;
      }
      .sa-service-label { color:#71807e; font-size:.7rem; letter-spacing:.1em; text-transform:uppercase; }
      .sa-service-state { color:#24594f; font-size:.84rem; font-weight:650; margin-top:.4rem; }
      [data-testid="stMetric"] {
        padding:1rem 1.1rem; border:1px solid #e8edec; border-radius:.85rem;
        background:#fff;
      }
      [data-testid="stMetricLabel"] p { color:#6c7a78; }
      [data-testid="stMetricValue"] { color:#183b37; }
      h1, h2, h3 { color:#172b2a; letter-spacing:-.025em; }
      div[data-testid="stAlert"] { border-radius:.8rem; }
      .block-container hr { border-color:#e6ebea; }
    </style>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        '<div class="sa-brand"><div class="sa-mark">S</div>'
        '<div><div class="sa-name">SentimentAI</div>'
        '<div class="sa-tagline">Review intelligence</div></div></div>',
        unsafe_allow_html=True,
    )
    selected_page = st.radio(
        "Workspace",
        list(PAGES),
        format_func=lambda page: f"{PAGE_ICONS[page]}   {page}",
        label_visibility="visible",
    )
    try:
        get_json("/health", timeout=2.0)
        service_state = "●  API online · model ready"
    except RuntimeError:
        service_state = "○  API offline · start FastAPI"
    st.markdown(
        '<div class="sa-service"><div class="sa-service-label">Model service</div>'
        f'<div class="sa-service-state">{service_state}</div></div>',
        unsafe_allow_html=True,
    )

st.divider()
PAGES[selected_page]()

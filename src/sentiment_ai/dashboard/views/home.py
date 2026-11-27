"""Home page with project and available dataset/model summaries."""

import json

import streamlit as st

from sentiment_ai.dashboard.components.api_client import get_json
from sentiment_ai.utils.config import PROJECT_ROOT


def render() -> None:
    """Render overview and real metadata when available."""
    st.title("Customer feedback sentiment")
    st.write(
        "Analyze customer review text as positive, neutral, or negative. "
        "Predictions come from the LSTM inference service through FastAPI."
    )
    try:
        model_info = get_json("/model/info")
        first, second, third = st.columns(3)
        first.metric("Model", str(model_info["architecture"]).upper())
        second.metric("Sentiment classes", len(model_info["labels"]))
        third.metric("Vocabulary size", model_info["vocabulary_size"])
    except RuntimeError as error:
        st.info(str(error))

    report_path = PROJECT_ROOT / "Artifacts" / "metadata" / "data_exploration.json"
    if report_path.is_file():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        st.subheader("Dataset overview")
        st.metric("Clean review sentences", report["rows_after_cleaning"])
        st.json(report["class_counts"])
        image_path = PROJECT_ROOT / "Artifacts" / "metadata" / "class_distribution.png"
        if image_path.is_file():
            st.image(str(image_path), caption="Dataset class distribution")
    else:
        st.info("Dataset exploration will appear after the source data is prepared.")

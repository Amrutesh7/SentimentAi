"""Validated CSV batch analysis and downloadable prediction results."""

import hashlib
import json

import pandas as pd
import streamlit as st

from sentiment_ai.dashboard.components.api_client import post_json
from sentiment_ai.dashboard.components.charts import render_sentiment_distribution
from sentiment_ai.dashboard.components.csv_validation import (
    load_review_csv,
    validate_review_column,
)
from sentiment_ai.utils.config import load_config

_API_CONFIG = load_config("configs/data.yaml")["api"]
MAX_UPLOAD_BYTES = int(_API_CONFIG["max_csv_upload_bytes"])
MAX_ROWS = int(_API_CONFIG["max_csv_rows"])
API_BATCH_SIZE = int(_API_CONFIG["max_batch_size"])


def render() -> None:
    """Upload CSV reviews, call bounded API batches, and show analytics."""
    st.title("Batch review analysis")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is None:
        st.caption("CSV files must be under 10 MiB and contain a text column.")
        return
    content = uploaded_file.getvalue()
    source_hash = hashlib.sha256(content).hexdigest()
    if st.session_state.get("batch_source_hash") != source_hash:
        st.session_state.pop("batch_results", None)
        st.session_state["batch_source_hash"] = source_hash
    try:
        dataframe = load_review_csv(
            content, MAX_UPLOAD_BYTES, MAX_ROWS
        )
    except ValueError as error:
        st.error(str(error))
        return

    text_column = st.selectbox("Select the review text column", dataframe.columns)
    if st.button("Analyze CSV", type="primary"):
        try:
            texts = validate_review_column(dataframe, text_column)
        except ValueError as error:
            st.error(str(error))
            return
        results = []
        progress = st.progress(0.0)
        try:
            text_values = texts.tolist()
            for start in range(0, len(text_values), API_BATCH_SIZE):
                response = post_json(
                    "/predict/batch",
                    {"texts": text_values[start : start + API_BATCH_SIZE]},
                    timeout=60.0,
                )
                results.extend(response["predictions"])
                progress.progress(min(1.0, len(results) / len(text_values)))
        except RuntimeError as error:
            st.error(str(error))
            return

        output = dataframe.copy()
        output["sentiment"] = [result["sentiment"] for result in results]
        output["confidence"] = [result["confidence"] for result in results]
        output["probabilities"] = [
            json.dumps(result["probabilities"], ensure_ascii=False)
            for result in results
        ]
        st.session_state["batch_results"] = output

    output = st.session_state.get("batch_results")
    if output is None:
        return
    st.subheader("Sentiment distribution")
    counts = output["sentiment"].value_counts()
    render_sentiment_distribution(counts)
    st.dataframe(output, width="stretch")
    st.download_button(
        "Download predictions CSV",
        data=output.to_csv(index=False).encode("utf-8"),
        file_name="sentiment_predictions.csv",
        mime="text/csv",
    )

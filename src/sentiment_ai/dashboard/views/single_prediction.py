"""Single-review prediction page."""

import streamlit as st

from sentiment_ai.dashboard.components.api_client import post_json
from sentiment_ai.dashboard.components.charts import render_probabilities
from sentiment_ai.utils.config import load_config

MAX_TEXT_LENGTH = int(load_config("configs/data.yaml")["api"]["max_text_length"])


def render() -> None:
    """Collect one review and display its predicted sentiment and probabilities."""
    st.title("Analyze one review")
    text = st.text_area("Review text", height=160, max_chars=MAX_TEXT_LENGTH)
    if st.button("Analyze review", type="primary", disabled=not text.strip()):
        try:
            result = post_json("/predict", {"text": text})
            st.subheader(result["sentiment"])
            st.metric("Confidence", f"{result['confidence']:.1%}")
            render_probabilities(result["probabilities"])
        except RuntimeError as error:
            st.error(str(error))

"""Reusable chart helpers for Streamlit pages."""

from collections.abc import Mapping

import pandas as pd
import streamlit as st


def render_probabilities(probabilities: Mapping[str, float]) -> None:
    """Display class probabilities as a simple labeled bar chart."""
    chart_data = pd.DataFrame.from_dict(
        dict(probabilities), orient="index", columns=["Probability"]
    )
    st.bar_chart(chart_data, y="Probability")


def render_sentiment_distribution(counts: pd.Series) -> None:
    """Display class counts in canonical sentiment order."""
    ordered = counts.reindex(["Negative", "Neutral", "Positive"], fill_value=0)
    st.bar_chart(ordered)

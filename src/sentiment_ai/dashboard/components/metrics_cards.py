"""Reusable metric-card rendering for the Streamlit dashboard."""

from collections.abc import Mapping
from typing import Any

import streamlit as st


def render_performance_metrics(metrics: Mapping[str, Any]) -> None:
    """Render the primary held-out evaluation metrics as cards."""
    columns = st.columns(4)
    for column, title, key in zip(
        columns,
        ("Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"),
        ("accuracy", "precision_macro", "recall_macro", "f1_macro"),
    ):
        column.metric(title, f"{float(metrics[key]):.3f}")
    st.metric("F1 (weighted)", f"{float(metrics['f1_weighted']):.3f}")

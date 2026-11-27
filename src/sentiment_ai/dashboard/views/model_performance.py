"""Display actual model performance artifacts when they exist."""

import json

import streamlit as st

from sentiment_ai.dashboard.components.metrics_cards import render_performance_metrics
from sentiment_ai.utils.config import PROJECT_ROOT


def render() -> None:
    """Show held-out metrics and generated plots without fabricated values."""
    st.title("Model performance")
    metadata_dir = PROJECT_ROOT / "Artifacts" / "metadata"
    metrics_path = metadata_dir / "metrics.json"
    if not metrics_path.is_file():
        st.info(
            "No held-out evaluation is available yet. Train and evaluate "
            "the model first."
        )
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    render_performance_metrics(metrics)
    for filename, caption in (
        ("confusion_matrix.png", "Confusion matrix on the held-out test set"),
        ("training_history.png", "Training and validation history"),
    ):
        image_path = metadata_dir / filename
        if image_path.is_file():
            st.image(str(image_path), caption=caption, width="stretch")
    st.subheader("Classification report")
    st.json(metrics["classification_report"])

from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_sidebar_navigation_switches_all_views_without_duplicate_pages():
    project_root = Path(__file__).resolve().parents[1]
    app_path = project_root / "src" / "sentiment_ai" / "dashboard" / "app.py"
    app = AppTest.from_file(app_path, default_timeout=20).run()

    assert not app.exception
    assert len(app.radio) == 1
    assert app.radio[0].label == "Workspace"

    expected_titles = {
        "Home": "Customer feedback sentiment",
        "Single Prediction": "Analyze one review",
        "Batch Analysis": "Batch review analysis",
        "Model Performance": "Model performance",
    }
    for page, expected_title in expected_titles.items():
        app.radio[0].set_value(page).run()
        assert not app.exception, [str(error.value) for error in app.exception]
        assert any(expected_title in title.value for title in app.title)

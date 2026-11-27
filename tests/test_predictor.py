import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tensorflow")
from sentiment_ai.inference.model_loader import ModelArtifacts, load_model_artifacts
from sentiment_ai.inference.predictor import Predictor
from sentiment_ai.preprocessing.tokenizer import VocabularyTokenizer


class FakeModel:
    def predict(self, inputs, verbose=0):
        return np.tile([0.1, 0.2, 0.7], (len(inputs), 1))


def make_predictor():
    tokenizer = VocabularyTokenizer().fit(["excellent quality", "not good"])
    metadata = {
        "labels": ["Negative", "Neutral", "Positive"],
        "max_sequence_length": 5,
        "padding": "post",
        "truncating": "post",
        "vocabulary_size": tokenizer.vocabulary_size,
    }
    return Predictor(ModelArtifacts(FakeModel(), tokenizer, metadata))


def test_predictor_returns_complete_single_and_batch_results():
    predictor = make_predictor()
    result = predictor.predict("Excellent quality")
    assert result["sentiment"] == "Positive"
    assert result["confidence"] == pytest.approx(0.7)
    assert set(result["probabilities"]) == {"Negative", "Neutral", "Positive"}
    assert len(predictor.predict_batch(["not good", "excellent quality"])) == 2


def test_predictor_rejects_empty_reviews():
    with pytest.raises(ValueError, match="non-empty"):
        make_predictor().predict("  ")


def test_model_loader_reports_missing_artifacts(tmp_path):
    with pytest.raises(FileNotFoundError, match="Missing model artifacts"):
        load_model_artifacts(
            tmp_path / "model.keras",
            tmp_path / "tokenizer.json",
            tmp_path / "metadata.json",
        )

import pytest

tf = pytest.importorskip("tensorflow")
from sentiment_ai.models.lstm_model import build_lstm_model
from sentiment_ai.models.model_factory import create_model

MODEL_CONFIG = {
    "vocabulary_size": 20,
    "max_sequence_length": 8,
    "embedding_dim": 4,
    "lstm_units": 3,
    "dense_units": 2,
    "dropout": 0.1,
    "num_classes": 3,
}


def test_lstm_model_has_three_class_softmax_output():
    model = build_lstm_model(MODEL_CONFIG)
    assert model.output_shape == (None, 3)
    assert any(isinstance(layer, tf.keras.layers.LSTM) for layer in model.layers)
    assert model.layers[-1].activation.__name__ == "softmax"


def test_factory_compiles_sparse_categorical_classifier():
    model = create_model(MODEL_CONFIG, {"optimizer": "adam", "learning_rate": 0.001})
    assert model.loss == "sparse_categorical_crossentropy"

"""Reusable single and batch prediction service."""

from typing import Any

import numpy as np

from sentiment_ai.inference.model_loader import ModelArtifacts
from sentiment_ai.preprocessing.sequence_processor import pad_sequences
from sentiment_ai.preprocessing.text_cleaner import clean_text


class Predictor:
    """Run consistent preprocessing and inference for text inputs."""

    def __init__(self, artifacts: ModelArtifacts) -> None:
        self.model = artifacts.model
        self.tokenizer = artifacts.tokenizer
        self.metadata = artifacts.metadata
        self.labels = [str(label) for label in self.metadata["labels"]]
        if self.labels != ["Negative", "Neutral", "Positive"]:
            raise ValueError(
                "Preprocessing metadata must use Negative/Neutral/Positive label order."
            )
        self.max_length = int(self.metadata["max_sequence_length"])
        self.padding = str(self.metadata["padding"])
        self.truncating = str(self.metadata["truncating"])
        self.lowercase = bool(self.metadata.get("lowercase", True))

    def predict(self, text: str) -> dict[str, Any]:
        """Predict one review and return class probabilities and confidence."""
        return self.predict_batch([text])[0]

    def predict_batch(self, texts: list[str]) -> list[dict[str, Any]]:
        """Predict multiple reviews in one model call."""
        if not texts:
            return []
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every review must be a non-empty string.")
        normalized_texts = [
            clean_text(text, lowercase=self.lowercase) for text in texts
        ]
        sequences = self.tokenizer.texts_to_sequences(normalized_texts)
        if any(not sequence for sequence in sequences):
            raise ValueError("Each review must contain at least one word token.")
        inputs = pad_sequences(
            sequences,
            self.max_length,
            padding=self.padding,
            truncating=self.truncating,
        )
        probabilities = np.asarray(self.model.predict(inputs, verbose=0))
        if probabilities.shape != (len(texts), len(self.labels)):
            raise RuntimeError(
                "Model output shape does not match the configured sentiment labels."
            )
        results = []
        for text, class_probabilities in zip(texts, probabilities):
            class_index = int(np.argmax(class_probabilities))
            probability_map = {
                label: float(class_probabilities[index])
                for index, label in enumerate(self.labels)
            }
            results.append(
                {
                    "text": text,
                    "sentiment": self.labels[class_index],
                    "confidence": float(class_probabilities[class_index]),
                    "probabilities": probability_map,
                }
            )
        return results

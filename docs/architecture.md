# Architecture

SentimentAI is a modular monolith with two runtime entry points: a FastAPI backend and a Streamlit dashboard. Training and evaluation run separately from prediction.

```text
Dataset → validation/cleaning → split → shared text preprocessing → LSTM training/evaluation
                                                            ↓ saved model + tokenizer
Streamlit → HTTP → FastAPI → inference service → preprocessing → LSTM
```

The `src/sentiment_ai` package separates data, preprocessing, models, training, evaluation, inference, API routes/schemas, dashboard views/components, and shared utilities. YAML files in `configs/` hold data, model, and training settings. Scripts orchestrate offline work; they do not run at API or dashboard startup.

The backend owns a single predictor instance during application startup. Streamlit communicates with FastAPI over HTTP and does not load TensorFlow artifacts. Training and inference share the same text cleaner, tokenizer vocabulary, sequence length, and label order. The inference model, tokenizer, and dashboard metadata are checked into Git so a deployment can start. Raw and processed training data remain local and excluded from Git.

## Current status

Data exploration, preprocessing, LSTM training, and held-out evaluation ran in Colab and were reproduced locally. The raw dataset and prepared sequence arrays are in the local workspace, alongside the exported Keras model, tokenizer, metrics, training history, and plots. Local model loading, FastAPI routes, Streamlit prediction, CSV upload, and performance page were smoke-tested.


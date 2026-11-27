# SentimentAI — Project Report

## 1. Introduction

SentimentAI is a deep learning system for analyzing customer feedback and visualizing sentiment predictions. Its mandatory classifier is an LSTM with Negative, Neutral, and Positive output classes. The data pipeline and LSTM training/evaluation ran in Colab and were reproduced locally; model and metrics are stored under `Artifacts/`.

## 2. Problem and objectives

The project aims to turn review text into three-class predictions with probability scores, provide single and CSV batch analysis, and expose results through FastAPI and Streamlit.

## 3. Dataset

Selected source: the official DynaSent v1.1 Round 1 Yelp training JSONL (`sentence`, `gold_label`, and `review_id` fields). The Colab exploration reported 94,459 source rows, of which 80,317 remained after invalid text/labels and duplicate/conflicting text were removed. The cleaned class counts were 14,003 negative, 44,967 neutral, and 21,347 positive. The raw file is present locally at `data/raw/` and excluded from Git and source ZIPs. It was downloaded and checksum-verified locally on 2026-11-26. The artifact bundle was exported from Colab on the same date. DynaSent examples are sentences extracted from Yelp reviews, not complete reviews. The dataset datasheet describes a CC BY 4.0 release and cautions that it cannot adjudicate whether Yelp Academic Dataset terms also apply.

## 4. Methodology

The pipeline validates schema, removes missing/blank/unsupported labels and duplicate/conflicting text, normalizes HTML/whitespace/case while preserving negations, and creates group-aware 80/10/10 splits. Sentences from the same source review are assigned together. Vocabulary fitting uses training text only. After text tokenization, 80,300 rows were split into 63,680 train, 8,268 validation, and 8,352 test examples. The TensorFlow/Keras model is an Embedding → LSTM → Dropout → Dense → three-class softmax network with a 20,000-word vocabulary, 128-dimensional embeddings, 64 LSTM units, 32 dense units, and 0.3 dropout.

## 5. Training and evaluation

Training used the configured Adam optimizer, sparse categorical cross-entropy, batch size 64, maximum 10 epochs, and early stopping on validation loss with patience 3. The saved history contains 4 epochs. Validation loss was lowest in epoch 1 (0.8495), then increased at every subsequent epoch; the saved checkpoint tracks the best validation-loss epoch.

## 6. System design

FastAPI loads trained artifacts once at startup and calls the shared inference service. Streamlit uses HTTP endpoints; it does not load TensorFlow models. Training, evaluation, inference, API, and dashboard code are separated into modules.

## 7. Results and discussion

Evaluation on the held-out 8,352-example test split produced:

| Metric | Result |
|---|---:|
| Accuracy | 0.6154 |
| Macro precision | 0.5986 |
| Macro recall | 0.6320 |
| Macro F1 | 0.5908 |
| Weighted F1 | 0.6298 |

Per-class precision/recall/F1 were 0.3818/0.7413/0.5040 for Negative, 0.8121/0.6076/0.6952 for Neutral, and 0.6017/0.5472/0.5732 for Positive. The confusion matrix, classification report, history JSON, and plots are in `Artifacts/metadata/`. The training curve shows training accuracy rising from 0.580 to 0.790 while validation loss worsens after epoch 1, indicating a generalization gap. The class distribution is imbalanced, with Neutral making up about 56% of cleaned examples. The saved score is a baseline result, not evidence of production-level accuracy.

## 8. Limitations and future work

The selected source is English-language Yelp review sentences and may not generalize to other products, domains, or regions. Neutral and mixed sentiment are ambiguous; rows without a gold label and rows labeled `mixed` are excluded. Class imbalance and the observed training/validation gap limit performance. Confidence is not a calibrated probability of correctness. FastAPI and Streamlit single-review, CSV, and performance flows were smoke-tested locally. A TF-IDF baseline has not been run.

## 9. References

Potts, C., Wu, Z., Geiger, A., and Kiela, D. (2020). *DynaSent: A Dynamic Benchmark for Sentiment Analysis*. ACL 2021. Dataset repository: https://github.com/cgpotts/dynasent. See also the [DynaSent datasheet](https://github.com/cgpotts/dynasent/blob/main/dynasent_datasheet.md) for data provenance and licensing caveats.

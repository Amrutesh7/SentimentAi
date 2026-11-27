# Methodology

## Dataset choice

The selected candidate is DynaSent Round 1, which contains naturally occurring sentences from Yelp reviews with human-validated positive, negative, and neutral labels. Use the official Round 1 training JSONL for the initial experiment. Exclude rows with missing labels or the `mixed` label. Do not use the crowdsourced Round 2 examples for the primary customer-review model. DynaSent examples are review sentences rather than full reviews, so reported scope and limitations must say so.

The source repository identifies DynaSent as CC BY 4.0 and provides a paper and datasheet; the datasheet notes it cannot adjudicate whether Yelp Academic Dataset terms also apply. Cite Potts et al. (2020), *DynaSent: A Dynamic Benchmark for Sentiment Analysis*. The artifact bundle was exported from Colab on 2026-11-26; the original archive download time was not separately recorded. The raw archive is not committed.

## Modeling protocol and run

The executed pipeline read 94,459 JSONL rows, cleaned them to 80,317 labeled rows, and excluded 17 additional rows without word tokens. It produced 63,680 train, 8,268 validation, and 8,352 test sequences using an 80/10/10 group-aware split with seed 42. `review_id` was used to keep sentences from one review in one partition. The vocabulary was fit only on training text. A TensorFlow/Keras Embedding-LSTM-Dropout-Dense-softmax model was trained with Adam, sparse categorical cross-entropy, batch size 64, and early stopping on validation loss. The label order is `Negative`, `Neutral`, `Positive` throughout training and inference.

## Reporting status and limitations

The held-out test metrics are 61.54% accuracy, 59.86% macro precision, 63.20% macro recall, 59.08% macro F1, and 62.98% weighted F1. The dataset is class-imbalanced (Neutral is about 56% of the cleaned rows), and validation loss worsened after the first epoch while training accuracy continued rising. The model's results should therefore be treated as an initial baseline with a generalization gap. No TF-IDF baseline has been run. The raw data is present locally and excluded from Git and source ZIPs.

import pytest

from sentiment_ai.preprocessing.text_cleaner import clean_text
from sentiment_ai.preprocessing.tokenizer import VocabularyTokenizer, tokenize


def test_clean_text_removes_html_normalizes_whitespace_and_keeps_negation():
    assert clean_text(" <b>NOT</b> good &amp; never ") == "not good & never"


def test_tokenizer_preserves_contractions_and_negations():
    assert tokenize("isn't good, never again") == ["isn't", "good", "never", "again"]


def test_vocabulary_is_fitted_from_training_text_and_maps_unseen_words_to_oov():
    tokenizer = VocabularyTokenizer(max_vocab_size=8).fit(
        ["good good product", "not bad"]
    )
    sequence = tokenizer.texts_to_sequences(["good unseen"])[0]
    assert sequence == [tokenizer.word_index["good"], tokenizer.OOV_ID]
    assert "unseen" not in tokenizer.word_index


def test_tokenizer_json_round_trip(tmp_path):
    tokenizer = VocabularyTokenizer(max_vocab_size=8).fit(["good not bad"])
    destination = tmp_path / "tokenizer.json"
    tokenizer.save(destination)
    loaded = VocabularyTokenizer.load(destination)
    assert loaded.word_index == tokenizer.word_index
    assert loaded.max_vocab_size == tokenizer.max_vocab_size


def test_tokenizer_rejects_empty_training_vocabulary():
    with pytest.raises(ValueError, match="no word tokens"):
        VocabularyTokenizer().fit(["!!!"])


def test_sequence_padding_and_truncation():
    np = pytest.importorskip("numpy")
    from sentiment_ai.preprocessing.sequence_processor import pad_sequences

    result = pad_sequences(
        [[4, 5, 6], [8]], max_length=2, padding="post", truncating="pre"
    )
    assert result.tolist() == [[5, 6], [8, 0]]
    assert result.dtype == np.int32

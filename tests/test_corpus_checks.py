import pandas as pd

from src.corpus_checks import jaccard, t1_overlap


def test_jaccard():
    assert jaccard("The cat sat", "the cat SAT") == 1.0
    assert jaccard("a b", "c d") == 0.0


def test_t1_overlap_flags_unrelated_rewrites():
    raw = pd.DataFrame([
        {"key": "k1", "source": "Human", "version_name": "orignal", "text": "the cat sat on the mat"},
        {"key": "k1", "source": "Human", "version_name": "chatgpt", "text": "the cat sat on a mat"},
        {"key": "k1", "source": "Human", "version_name": "dipper(high)", "text": "royal arms of germany"},
    ])
    result = t1_overlap(raw).set_index("paraphraser")
    assert result.loc["ChatGPT", "share_word_jaccard_lt_0.1"] == 0.0
    assert result.loc["Dipper(high)", "share_word_jaccard_lt_0.1"] == 1.0
    assert result.loc["PaLM", "n_t1"] == 0

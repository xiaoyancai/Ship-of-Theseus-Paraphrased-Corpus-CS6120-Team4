import numpy as np
import pandas as pd

from src.meaning_audit import (
    aggregate, build_pairs, nli_scores, pick_examples, random_origin_pairs, score_pairs, split_sentences, windows,
)


def fake_predict(pairs):
    # Entailment when the hypothesis appears in the premise, else neutral.
    return np.array([[0.0, 1.0, 0.0] if h in p else [0.0, 0.0, 1.0] for p, h in pairs])


def sample_frame():
    rows = []
    for i, paraphraser in enumerate(["ChatGPT", "Dipper"]):
        for k in range(4):
            chain = f"d::{k}::Human::{paraphraser}"
            t0 = f"Doc {k} starts here. It has a second point. Final remark {k}."
            texts = {"t0": t0, "t1": t0, "t2": f"Doc {k} starts here. Something new.", "t3": f"Unrelated {k}."}
            for stage, text in texts.items():
                rows.append({"chain_id": chain, "chain_idx": i * 4 + k, "dataset": "d", "key": str(k),
                             "source": "Human", "source_group": "Human", "paraphraser": paraphraser,
                             "group_id": f"d::{k}", "stage": stage, "text": text,
                             "bleu": 0.1 * k, "word_2gram_f1": 0.1, "pos_2gram_f1": 0.5,
                             "sbert_cosine": 1.0 - 0.1 * k, "bertscore_f1": 0.9})
    return pd.DataFrame(rows)


def test_sentences_and_windows():
    assert split_sentences("One two. Three four.") == ["One two.", "Three four."]
    assert len(split_sentences(" ".join(["w"] * 130), max_words=60)) == 3
    assert windows(["a", "b"], (3,)) == ["a b"]
    assert windows(["a", "b", "c", "d"], (3,)) == ["a b c", "b c d"]
    assert windows(["a", "b", "c"], (1, 3)) == ["a", "b", "c", "a b c"]


def test_aggregate_entailed_by_any_window_else_contradicted():
    probs = np.array([[[0.9, 0.1, 0.0], [0.0, 0.8, 0.2]], [[0.7, 0.1, 0.2], [0.6, 0.2, 0.2]]])
    result = aggregate(probs)
    assert result["entail"] == 0.5 and result["contra"] == 0.5


def test_identical_text_is_fully_entailed_and_unrelated_is_not():
    scores = nli_scores(["A cat sat. A dog ran.", "A cat sat."], ["A cat sat. A dog ran.", "Zebras fly."], fake_predict)
    assert scores.loc[0, "entail"] == 1.0
    assert scores.loc[1, "entail"] == 0.0


def test_pairs_scores_and_examples():
    sample = sample_frame()
    pairs = build_pairs(sample)
    assert len(pairs) == 8 * 3 and pairs["t0_text"].notna().all()
    scored = score_pairs(pairs, fake_predict)
    t1 = scored[scored["stage"].eq("t1")]
    assert t1["nli_f1"].eq(1.0).all() and t1["nli_preserved"].eq(1.0).all()
    assert scored.loc[scored["stage"].eq("t3"), "nli_f1"].eq(0.0).all()
    examples = pick_examples(scored)
    assert set(examples["paraphraser"]) == {"ChatGPT", "Dipper"}
    assert not examples.duplicated(["paraphraser", "chain_id"]).any()


def test_random_pairs_never_share_a_group():
    random = random_origin_pairs(sample_frame(), per_dataset=10)
    assert len(random) == 10
    assert (random["t0_text"] != random["text"]).all()

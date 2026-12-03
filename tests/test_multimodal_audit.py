"""Checks for the RQ1 multi-modal audit metrics, pairing and normalization."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src import multimodal_audit as audit


def test_overlap_f1_edge_cases():
    a = Counter({("x",): 2, ("y",): 1})
    assert audit.overlap_f1(a, a) == 1.0
    assert audit.overlap_f1(a, Counter({("z",): 3})) == 0.0
    assert audit.overlap_f1(Counter(), Counter()) == 1.0
    assert audit.overlap_f1(a, Counter()) == 0.0
    # shared = min(2,1) + min(1,1) = 2; F1 = 2*2 / (3 + 2)
    assert audit.overlap_f1(a, Counter({("x",): 1, ("y",): 1})) == pytest.approx(0.8)


def test_ngram_counts():
    assert audit.ngram_counts(["a", "b", "a", "b"], 2) == Counter({("a", "b"): 2, ("b", "a"): 1})
    assert audit.ngram_counts(["a"], 2) == Counter()


def test_profiles_with_spacy_share_one_token_stream():
    spacy = pytest.importorskip("spacy")
    nlp = spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])
    first = audit.doc_profile(nlp("The cat sat on the mat."))
    same = audit.compare_profiles(first, audit.doc_profile(nlp("The cat sat on the mat.")))
    assert all(value == 1.0 for value in same.values())
    # Same POS skeleton, different words: skeleton overlap stays higher than skin.
    other = audit.compare_profiles(first, audit.doc_profile(nlp("A dog lay on a rug.")))
    assert other["pos_2gram_f1"] > other["word_2gram_f1"]
    assert sum(first["word_1"].values()) == sum(first["pos_1"].values())


def test_feature_distances():
    columns = audit.POS_COLUMNS + ["dependency_depth"] + audit.STYLE_FEATURES
    ref = pd.DataFrame([dict.fromkeys(columns, 0.0)])
    cand = ref.copy()
    ref.loc[0, ["pos_NOUN", "pos_VERB"]] = [0.6, 0.4]
    cand.loc[0, ["pos_NOUN", "pos_VERB"]] = [0.4, 0.6]
    ref.loc[0, ["dependency_depth", "type_token_ratio"]] = [3.0, 2.0]
    cand.loc[0, ["dependency_depth", "type_token_ratio"]] = [4.5, 4.0]
    cand.loc[0, "average_word_length"] = np.nan
    result = audit.feature_distances(ref, cand).iloc[0]
    assert result["pos_tv"] == pytest.approx(0.2)
    assert result["dependency_depth_absdiff"] == pytest.approx(1.5)
    assert result["type_token_ratio_dist"] == pytest.approx(2 / 6)
    assert result["sentence_length_mean_dist"] == 0.0  # both zero
    assert np.isnan(result["average_word_length_dist"])


def test_departure_direction():
    assert audit.departure([0.25], "bleu")[0] == pytest.approx(0.75)
    assert audit.departure([0.25], "pos_tv")[0] == pytest.approx(0.25)


def test_window_text():
    assert audit.window_text("") == [""]
    windows = audit.window_text(" ".join(["w"] * 330), window=160)
    assert [len(w.split()) for w in windows] == [160, 160, 10]


def test_cluster_bootstrap_ratio():
    num = np.array([1.0, 2.0, 3.0, np.nan])
    den = np.ones(4)
    groups = np.array(["a", "a", "b", "c"])
    point, low, high = audit.cluster_bootstrap_ratio(num, den, groups, samples=500, random_state=1)
    assert point == pytest.approx(2.0)
    assert low <= point <= high
    again = audit.cluster_bootstrap_ratio(num, den, groups, samples=500, random_state=1)
    assert again == (point, low, high)


def _toy_chains():
    rows = []
    for dataset in ["d1", "d2"]:
        for k in range(4):
            for source, group in [("Human", "Human"), ("OpenAI", "LLM")]:
                for paraphraser in ["ChatGPT", "Dipper"]:
                    base = f"{dataset} {k} {source} original text"
                    rows.append({
                        "dataset": dataset, "key": f"{dataset}-{k}", "source": source,
                        "source_group": group, "paraphraser": paraphraser,
                        "group_id": f"{dataset}::{dataset}-{k}",
                        "t0": base, "t1": base + f" {paraphraser} one",
                        "t2": base + f" {paraphraser} two", "t3": base + f" {paraphraser} three",
                    })
    chains = pd.DataFrame(rows)
    chains["chain_idx"] = np.arange(len(chains))
    return chains


def test_pairs_and_random_baseline_pairs():
    chains = _toy_chains()
    texts, ids = audit.build_text_index(chains)
    pairs = audit.build_chain_pairs(chains, ids)
    assert len(pairs) == 3 * len(chains)
    assert (texts[pairs["ref_id"]] == chains["t0"].to_numpy().repeat(1).tolist() * 3).all()
    random_pairs = audit.build_random_pairs(chains, ids, per_dataset=20, seed=0)
    assert set(random_pairs["dataset"]) == {"d1", "d2"}
    assert (random_pairs["group_id"] != random_pairs["cand_group_id"]).all()
    assert (random_pairs["ref_id"] != random_pairs["cand_id"]).all()
    # Random pairs stay within a dataset.
    ref_dataset = pd.Series(texts[random_pairs["ref_id"]]).str.split().str[0]
    cand_dataset = pd.Series(texts[random_pairs["cand_id"]]).str.split().str[0]
    assert (ref_dataset == cand_dataset).all()


def test_normalization_and_front_load_share():
    scores = pd.DataFrame({
        "chain_idx": [0, 0, 0, 1, 1, 1],
        "group_id": ["g0"] * 3 + ["g1"] * 3,
        "dataset": ["d"] * 6,
        "paraphraser": ["P"] * 6,
        "source_group": ["Human"] * 6,
        "stage": ["t1", "t2", "t3"] * 2,
        "bleu": [0.6, 0.5, 0.4, 0.8, 0.7, 0.6],
    })
    random_scores = pd.DataFrame({"dataset": ["d", "d"], "bleu": [0.2, 0.2]})
    baselines = audit.compute_baselines(random_scores, ["bleu"])
    assert baselines.loc["d", "bleu"] == pytest.approx(0.8)
    normalized = audit.normalized_departures(scores, baselines, ["bleu"])
    assert normalized["bleu"].iloc[0] == pytest.approx(0.4 / 0.8)
    summary = audit.summarize(scores, normalized, ["bleu"], bootstrap_samples=0)
    overall = summary[summary["scope"].eq("all")].set_index("stage")
    assert overall.loc["T1", "normalized_departure"] == pytest.approx((0.5 + 0.25) / 2)
    # (0.4 + 0.2) / (0.6 + 0.4) departure at T1 vs T3
    assert overall.loc["T1/T3", "normalized_departure"] == pytest.approx(0.6)
    table = audit.fragility_table(summary)
    assert table.loc[0, "metric"] == "bleu" and table.loc[0, "rank_t1"] == 1


def test_stratified_selection_is_reproducible():
    chains = _toy_chains()
    first = audit.select_dashboard_chains(chains, per_cell=1, seed=3)
    assert np.array_equal(first, audit.select_dashboard_chains(chains, per_cell=1, seed=3))
    picked = chains.set_index("chain_idx").loc[first]
    assert picked.groupby(["dataset", "paraphraser", "source_group"]).size().eq(1).all()

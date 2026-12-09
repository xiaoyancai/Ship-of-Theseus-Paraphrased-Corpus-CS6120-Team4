import json

import pandas as pd

from src.meaning_audit import nli_departure
from src.multimodal_audit import METRICS
from src.rq1_all_settings import main

POOLS = [("canonical", "4 canonical", 0.2), ("all", "all", 0.4), ("paraphraser", "ChatGPT", 0.1),
         ("paraphraser", "Dipper(high)", 0.9)]
NLI = ["nli_fwd", "nli_bwd", "nli_contra_fwd", "nli_f1", "nli_preserved"]


def corpus_summary():
    rows = []
    for scope, value, base in POOLS:
        for metric, (family, label, kind) in METRICS.items():
            bump = 0.1 if family == "skin" else 0.0  # skin departs more than skeleton
            for step, stage in enumerate(["T1", "T2", "T3"], start=1):
                d = base + bump + 0.05 * step
                rows.append({"scope": scope, "value": value, "metric": metric, "family": family, "label": label,
                             "kind": kind, "stage": stage, "n": 100 if scope == "all" else 40, "n_groups": 10,
                             "raw_mean": 1 - d, "departure_mean": d, "normalized_departure": d,
                             "normalized_departure_ci_low": d - 0.01, "normalized_departure_ci_high": d + 0.01})
            rows.append({**rows[-1], "stage": "T1/T3", "normalized_departure": 0.8,
                         "normalized_departure_ci_low": 0.75, "normalized_departure_ci_high": 0.85})
    return pd.DataFrame(rows)


def meaning_summary():
    rows = []
    for scope, value, base in POOLS + [("random", "unrelated T0 pairs", 0.0)]:
        stages = ["RANDOM"] if scope == "random" else ["T1", "T2", "T3"]
        for stage in stages:
            for metric in NLI:
                mean = 0.05 if scope == "random" else 1 - base
                rows.append({"scope": scope, "value": value, "stage": stage, "metric": metric,
                             "n": 294 if scope == "all" else 42, "n_groups": 40, "mean": mean,
                             "ci_low": mean - 0.05, "ci_high": mean + 0.05})
    return pd.DataFrame(rows)


def test_nli_departure_reads_the_requested_pool():
    summary = meaning_summary()
    canonical, pooled = nli_departure(summary), nli_departure(summary, "all")
    assert canonical["T0"] == pooled["T0"] == 0.0
    assert round(canonical["T3"], 6) == round(0.2 / 0.95, 6) and round(pooled["T3"], 6) == round(0.4 / 0.95, 6)


def test_all_settings_outputs_use_the_seven_setting_pool(tmp_path):
    corpus, meaning = tmp_path / "corpus.csv", tmp_path / "meaning.csv"
    corpus_summary().to_csv(corpus, index=False)
    meaning_summary().to_csv(meaning, index=False)
    results, figures = tmp_path / "results", tmp_path / "figures"
    out = main(["--corpus-summary", str(corpus), "--meaning-summary", str(meaning),
                "--results-dir", str(results), "--figures-dir", str(figures)])

    assert {p.name for p in figures.iterdir()} == {
        "style_vs_meaning_decay.png", "skeleton_vs_skin.png", "fragility_ranking_all7.png"}
    assert not (results / "_unused.png").exists()
    assert out == json.loads((results / "rq1_all7_summary.json").read_text())
    assert out["all"]["n_chains"] == 100 and out["canonical"]["n_chains"] == 40
    assert round(out["all"]["family_departure"]["skin"]["T3"], 3) == 0.65
    assert round(out["canonical"]["family_departure"]["skin"]["T3"], 3) == 0.45
    assert out["all"]["t3_word_vs_pos"]["2-gram"] == [0.65, 0.55]

    nli = pd.read_csv(results / "meaning_nli_t3_all7.csv")
    assert nli["scope"].tolist() == ["paraphraser", "paraphraser", "canonical", "all", "random"]
    assert nli["value"].iloc[0] == "ChatGPT"  # settings sorted by pass rate, highest first
    assert out["all"]["nli_t3_n"] == 294 and out["unrelated_nli_pass"] == 0.05
    decay = pd.read_csv(results / "family_decay_all7.csv").set_index("family")
    assert round(decay.loc["skin", "T3"], 3) == 0.65

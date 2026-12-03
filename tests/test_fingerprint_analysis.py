import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.fingerprint_analysis import bootstrap_ci, metrics_from_confusion, permutation_importance
from src.paraphraser_fingerprint import LABELS, prepare_data
from tests.test_paraphraser_fingerprint import fixture_data


def random_labels(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(LABELS, n)
    pred = np.where(rng.random(n) < 0.6, y, rng.choice(LABELS, n))
    return y, pred, rng.integers(0, 50, n)


def test_confusion_metrics_match_sklearn():
    y, pred, _ = random_labels()
    counts = pd.crosstab(pd.Categorical(y, LABELS), pd.Categorical(pred, LABELS), dropna=False).to_numpy()
    result = metrics_from_confusion(counts)
    assert np.isclose(result["accuracy"], accuracy_score(y, pred))
    assert np.isclose(result["macro_f1"], f1_score(y, pred, labels=LABELS, average="macro", zero_division=0))


def test_bootstrap_interval_brackets_point():
    y, pred, groups = random_labels()
    result = bootstrap_ci(y, pred, groups, samples=300)
    for point, low, high in result.values():
        assert low <= point <= high
    assert np.isclose(result["accuracy"][0], accuracy_score(y, pred))


def test_permutation_importance_finds_the_informative_feature():
    rng = np.random.default_rng(1)
    y = rng.choice(LABELS, 600)
    X = pd.DataFrame({"signal": [LABELS.index(v) for v in y] + rng.normal(0, 0.1, 600), "noise": rng.normal(size=600)})
    model = LogisticRegression(max_iter=2000).fit(X, y)
    result = permutation_importance(model, X, y, {"signal": ["signal"], "noise": ["noise"]}, repeats=3)
    scores = result.set_index("feature")["importance_mean"]
    assert scores["signal"] > 0.3 and abs(scores["noise"]) < 0.05


def test_prepare_data_selects_requested_stage():
    data = prepare_data(fixture_data(), "t3")
    assert set(data["stage"]) == {"t3"} and set(data["label"]) == set(LABELS)

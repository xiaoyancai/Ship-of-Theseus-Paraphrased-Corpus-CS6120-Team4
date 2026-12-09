import pandas as pd
import pytest

from src.identity_gap_figure import plot_identity_gap, remaining_difference


def toy_separation():
    return pd.DataFrame({
        "stage": ["t0", "t1", "t2", "t3"],
        "centroid_distance": [0.4, 0.2, 0.2, 0.1],
        "human_pca1": [0.2, 0.1, 0.0, -0.1],
        "human_pca2": [0.0, 0.0, 0.1, 0.2],
        "llm_pca1": [0.0, 0.0, -0.1, -0.2],
        "llm_pca2": [-0.3, -0.2, -0.1, 0.1],
    })


def toy_sensitivity():
    rows = []
    for condition, scores in [("with_dipper_high", [0.9, 0.7, 0.6, 0.55]),
                              ("without_dipper_high", [0.9, 0.8, 0.7, 0.6])]:
        for stage, score in zip(["T0", "T1", "T2", "T3"], scores):
            rows.append({"condition": condition, "stage": stage, "balanced_accuracy": score})
    return pd.DataFrame(rows)


def test_remaining_difference_is_share_of_t0():
    result = remaining_difference(toy_separation(), toy_sensitivity())
    assert result["stage"].tolist() == ["T0", "T1", "T2", "T3"]
    assert result["style_gap_pct"].tolist() == pytest.approx([100, 50, 50, 25])
    assert result["classifier_edge_pct"].tolist() == pytest.approx([100, 50, 25, 12.5])


def test_remaining_difference_uses_requested_condition():
    result = remaining_difference(toy_separation(), toy_sensitivity(), "without_dipper_high")
    assert result["classifier_edge_pct"].tolist() == pytest.approx([100, 75, 50, 25])


def test_remaining_difference_rejects_missing_stage():
    with pytest.raises(ValueError, match="Missing stages"):
        remaining_difference(toy_separation().iloc[:3], toy_sensitivity())


def test_plot_identity_gap_writes_png(tmp_path):
    separation = toy_separation()
    output = tmp_path / "gap.png"
    plot_identity_gap(separation, remaining_difference(separation, toy_sensitivity()), output)
    assert output.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

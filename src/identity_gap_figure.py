"""Plain-language RQ2 identity figure built from saved results.

Reads ``rq2_identity_separation.csv`` and ``rq2_sensitivity_metrics.csv`` from
``data/results/update2/``. The figure shows how much of the T0 style gap
between human- and LLM-sourced texts is left at each stage. The gap is the
distance between the average human-sourced and the average LLM-sourced text
in the saved PCA projection, expressed as a percentage of its T0 value, so 0%
means the two group averages coincide. The saved CSV also records the
classifier edge (balanced accuracy of the T0-trained classifier minus 50%) on
the same scale.

Axis wording comes from the loadings of the saved PCA (23 standardized
features, oriented as in ``rq2_pca_embeddings.csv``). PC1 rises with nouns,
word length, dependency depth, prepositions and sentence length, and falls
with pronouns, auxiliaries, adverbs, subordinators and particles. PC2 rises
with numbers, punctuation, symbols and proper nouns, and falls with verbs,
subordinators, particles and sentence length.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402


STAGES = ["T0", "T1", "T2", "T3"]
CHANCE = 0.5
INK, BODY, GRID = "#1A202C", "#4A5568", "#E2E8F0"
GAP_COLOR = "#6a4c93"
HUMAN_COLOR, LLM_COLOR = "#2b6cb0", "#d95f02"


def _by_stage(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["stage"] = frame["stage"].str.upper()
    missing = sorted(set(STAGES) - set(frame["stage"]))
    if missing:
        raise ValueError(f"Missing stages: {missing}")
    return frame.set_index("stage").reindex(STAGES)


def remaining_difference(
    separation: pd.DataFrame,
    sensitivity: pd.DataFrame,
    condition: str = "with_dipper_high",
) -> pd.DataFrame:
    """Return the share of the T0 human-LLM difference left at each stage."""
    separation = _by_stage(separation)
    accuracy = _by_stage(sensitivity.loc[sensitivity["condition"].eq(condition)])
    distance = separation["centroid_distance"]
    edge = accuracy["balanced_accuracy"] - CHANCE
    if distance["T0"] <= 0 or edge["T0"] <= 0:
        raise ValueError("T0 must show a positive human-LLM difference")
    return pd.DataFrame({
        "stage": STAGES,
        "centroid_distance": distance.to_numpy(),
        "balanced_accuracy": accuracy["balanced_accuracy"].to_numpy(),
        "style_gap_pct": (distance / distance["T0"] * 100).to_numpy(),
        "classifier_edge_pct": (edge / edge["T0"] * 100).to_numpy(),
    })


def plot_identity_gap(
    separation: pd.DataFrame,
    remaining: pd.DataFrame,
    output_path: Path,
    explained_variance: tuple[float, float] | None = None,
) -> None:
    separation = _by_stage(separation)
    remaining = remaining.set_index("stage").reindex(STAGES)
    plt.rcParams.update({
        "font.size": 12, "text.color": INK, "axes.labelcolor": BODY,
        "xtick.color": BODY, "ytick.color": BODY, "axes.edgecolor": GRID,
    })
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.05, 1]}
    )

    x = list(range(len(STAGES)))
    values = remaining["style_gap_pct"]
    left.plot(x, values.to_numpy(), color=GAP_COLOR, linewidth=2.5, marker="o", markersize=8,
              markeredgecolor="white", markeredgewidth=1.5, zorder=3)
    for i, stage in enumerate(STAGES):
        below = stage == "T1"  # keeps the label clear of the line falling from T0
        left.annotate(f"{values[stage]:.0f}%", (x[i], values[stage]),
                      xytext=(0, -12 if below else 12), textcoords="offset points",
                      ha="center", va="top" if below else "bottom", fontweight="bold")
    left.annotate("About half the gap\nis gone after one rewrite",
                  xy=(1, values["T1"]), xytext=(1.25, 82),
                  arrowprops={"arrowstyle": "->", "color": BODY, "lw": 1.2, "shrinkB": 8})
    left.axhline(0, color=BODY, linewidth=1)
    left.text(0.02, 3, "0% = the two group averages are the same", fontsize=10.5, color=BODY)
    left.set_xticks(x, ["T0\noriginal", "T1", "T2", "T3"])
    left.set_xlim(-0.3, 3.3)
    left.set_ylim(-2, 112)
    left.set_yticks(range(0, 101, 25), [f"{v}%" for v in range(0, 101, 25)])
    left.set_ylabel("Style gap left (% of T0)")
    left.grid(axis="y", color=GRID, linewidth=1)
    left.set_axisbelow(True)
    left.spines[["top", "right"]].set_visible(False)
    left.set_title("How much of the human–LLM style gap is left?", loc="left",
                   fontsize=15, fontweight="bold", pad=12)

    for stage in STAGES:
        hx, hy = separation.loc[stage, ["human_pca1", "human_pca2"]]
        lx, ly = separation.loc[stage, ["llm_pca1", "llm_pca2"]]
        right.plot([hx, lx], [hy, ly], color=BODY, linestyle=(0, (3, 3)), linewidth=1.2, zorder=1)
        if stage in ("T0", "T3"):
            right.annotate(f"gap {separation.loc[stage, 'centroid_distance']:.2f}",
                           ((hx + lx) / 2, (hy + ly) / 2), xytext=(8, 0),
                           textcoords="offset points", fontsize=11, va="center")
    label_offsets = {
        "human": [(8, 4), (-6, -20), (8, 4), (8, 4)],
        "llm": [(-26, 4), (-26, -18), (-26, 4), (-26, 6)],
    }
    for prefix, color, label in [("human", HUMAN_COLOR, "Human-written originals"),
                                 ("llm", LLM_COLOR, "LLM-written originals")]:
        xs = separation[f"{prefix}_pca1"].to_numpy()
        ys = separation[f"{prefix}_pca2"].to_numpy()
        right.scatter(xs, ys, s=70, color=color, edgecolor="white", linewidth=1.5,
                      zorder=3, label=label)
        for i in range(len(STAGES) - 1):
            right.annotate("", xy=(xs[i + 1], ys[i + 1]), xytext=(xs[i], ys[i]),
                           arrowprops={"arrowstyle": "-|>", "color": color, "lw": 2,
                                       "shrinkA": 6, "shrinkB": 6}, zorder=2)
        for i, stage in enumerate(STAGES):
            right.annotate(stage, (xs[i], ys[i]), xytext=label_offsets[prefix][i],
                           textcoords="offset points", fontsize=11)
    pc1, pc2 = ("PC1", "PC2") if explained_variance is None else (
        f"PC1, {explained_variance[0]:.0%}",
        f"PC2, {explained_variance[1]:.0%}",
    )
    right.set_xlabel(f"← conversational        {pc1}        dense, noun-heavy →")
    right.set_ylabel(f"← verb-heavy      {pc2}      numbers, names →")
    right.grid(color=GRID, linewidth=1)
    right.set_axisbelow(True)
    right.spines[["top", "right"]].set_visible(False)
    right.legend(loc="upper right", frameon=False, fontsize=11)
    right.margins(0.18)
    right.set_title("The average text of each group, stage by stage", loc="left",
                    fontsize=15, fontweight="bold", pad=12)

    fig.text(0.01, 0.015,
             "Each text is described by 23 style features (part-of-speech mix, sentence and word "
             "length, punctuation, vocabulary richness, parse depth). Gap = distance between the "
             "average\nhuman-sourced and average LLM-sourced text in PCA space (right), shown "
             "on the left as a share of its T0 value. All 7 datasets, all variants.",
             fontsize=10, color=BODY, va="bottom")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def run(project_root: Path) -> pd.DataFrame:
    update2 = project_root / "data" / "results" / "update2"
    separation = pd.read_csv(update2 / "rq2_identity_separation.csv")
    sensitivity = pd.read_csv(update2 / "rq2_sensitivity_metrics.csv")
    remaining = remaining_difference(separation, sensitivity)
    summary = json.loads((update2 / "rq2_identity_trajectory_summary.json").read_text())
    explained = tuple(summary["pca_explained_variance_ratio"][:2])
    results_dir = project_root / "data" / "results" / "final"
    figures_dir = project_root / "figures" / "final"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    remaining.to_csv(results_dir / "rq2_identity_gap.csv", index=False)
    plot_identity_gap(separation, remaining, figures_dir / "rq2_identity_gap.png", explained)
    return remaining


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    print(run(args.project_root).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

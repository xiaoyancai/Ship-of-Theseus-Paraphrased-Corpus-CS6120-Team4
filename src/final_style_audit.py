from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

STAGES = ("t0", "t1", "t2", "t3")
IDS = ("dataset", "key", "source", "paraphraser")
STYLE = (
    "type_token_ratio", "sentence_length_mean", "sentence_length_variance",
    "punctuation_frequency", "average_word_length",
)
POS = (
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN",
    "NUM", "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
)
POS_COLS = tuple(f"pos_{tag}" for tag in POS)
METRIC_COLS = (
    "pos_total_variation", "dependency_depth", "depth_signed_change",
    "depth_absolute_change", *STYLE, "bleu", "rougeL_f1",
)


def validate_alignment(features: pd.DataFrame) -> dict:
    """Require one complete, unique four-stage chain per document and setting."""
    required = set(IDS) | {"group_id", "source_group", "stage", "dependency_depth"} | set(STYLE) | set(POS_COLS)
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Missing feature columns: {sorted(missing)}")
    if features[list(IDS) + ["group_id", "source_group", "stage"]].isna().any().any():
        raise ValueError("Missing document identifiers or stage")
    if features.duplicated([*IDS, "stage"]).any():
        raise ValueError("Duplicate document-stage feature rows")
    counts = features.groupby(list(IDS), sort=False).stage.agg(["size", "nunique"])
    if not counts["size"].eq(4).all() or not counts["nunique"].eq(4).all():
        raise ValueError("Each document/paraphraser must have exactly four stages")
    if set(features.stage) != set(STAGES):
        raise ValueError("Unexpected or missing stage labels")
    expected_groups = features.dataset.astype(str) + "::" + features.key.astype(str)
    if not features.group_id.eq(expected_groups).all():
        raise ValueError("Inconsistent group_id: expected dataset::key")
    expected_sources = np.where(features.source.eq("Human"), "Human", "LLM")
    if not features.source_group.eq(expected_sources).all():
        raise ValueError("Inconsistent source_group")
    pos = features[list(POS_COLS)].to_numpy(dtype=float)
    if not np.isfinite(pos).all() or (pos < 0).any() or not np.allclose(pos.sum(axis=1), 1, atol=2e-5):
        raise ValueError("Invalid POS distributions")
    if not np.isfinite(features.dependency_depth.to_numpy(dtype=float)).all():
        raise ValueError("Invalid dependency depths")
    original = features[features.stage.eq("t0")]
    if original.groupby(["dataset", "key", "source"])[list(POS_COLS) + ["dependency_depth"]].nunique(dropna=False).gt(1).any().any():
        raise ValueError("T0 features disagree across paraphrasers for the same source")
    return {
        "complete_chains": int(len(original)),
        "stage_rows": int(len(features)),
        "datasets": sorted(features.dataset.unique().tolist()),
        "paraphrasers": sorted(features.paraphraser.unique().tolist()),
        "source_categories": features.source_group.value_counts().to_dict(),
    }


def validate_text_chains(chains: pd.DataFrame, features: pd.DataFrame) -> None:
    """Optionally verify full text availability when update2_chains.pkl is present."""
    expected = set(IDS) | set(STAGES)
    if not expected.issubset(chains.columns):
        raise ValueError(f"Text chains lack columns: {sorted(expected.difference(chains.columns))}")
    if chains.duplicated(list(IDS)).any() or chains[list(STAGES)].isna().any().any():
        raise ValueError("Duplicate or missing text chains")
    if chains[list(STAGES)].apply(lambda col: col.astype(str).str.strip().eq("")).any().any():
        raise ValueError("Empty text version")
    keys = features.loc[features.stage.eq("t0"), list(IDS)]
    coverage = keys.merge(chains[list(IDS)], on=list(IDS), how="outer", indicator=True, validate="one_to_one")
    if not coverage._merge.eq("both").all():
        raise ValueError("Text and feature chain keys differ")
    if chains.groupby(["dataset", "key", "source"]).t0.nunique().gt(1).any():
        raise ValueError("T0 text differs across paraphrasers")


def document_metrics(features: pd.DataFrame, lexical: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Join each stage to its own T0; attach existing lexical scores by exact key."""
    validate_alignment(features)
    t0 = features.loc[features.stage.eq("t0"), [*IDS, *POS_COLS, "dependency_depth"]].rename(
        columns={name: f"t0_{name}" for name in [*POS_COLS, "dependency_depth"]}
    )
    details = features[[*IDS, "group_id", "source_group", "stage", *POS_COLS, "dependency_depth", *STYLE]].merge(
        t0, on=list(IDS), how="left", validate="many_to_one"
    )
    if details.t0_dependency_depth.isna().any():
        raise ValueError("A stage is missing its T0 reference")
    details["pos_total_variation"] = 0.5 * np.abs(
        details[list(POS_COLS)].to_numpy() - details[[f"t0_{name}" for name in POS_COLS]].to_numpy()
    ).sum(axis=1)
    details["depth_signed_change"] = details.dependency_depth - details.t0_dependency_depth
    details["depth_absolute_change"] = details.depth_signed_change.abs()
    details = details.drop(columns=[f"t0_{name}" for name in [*POS_COLS, "dependency_depth"]])

    lexical_keys = [*IDS, "stage"]
    if "generation" not in lexical or not set(IDS).issubset(lexical) or not {"bleu", "rougeL_f1"}.issubset(lexical):
        raise ValueError("Invalid Update 1 lexical score schema")
    overlap = lexical.rename(columns={"generation": "stage", "paraphraser": "canonical_paraphraser"}).copy()
    overlap["paraphraser"] = overlap.canonical_paraphraser.replace({"Pegasus": "Pegasus(full)"})
    if overlap.duplicated(lexical_keys).any():
        raise ValueError("Duplicate lexical-score identifiers")
    lexical_keys_frame = overlap[lexical_keys].merge(details[lexical_keys], on=lexical_keys, how="left", indicator=True, validate="one_to_one")
    if not lexical_keys_frame._merge.eq("both").all():
        raise ValueError("Update 1 lexical scores are not fully aligned to Update 2 features")
    details = details.merge(overlap[lexical_keys + ["bleu", "rougeL_f1"]], on=lexical_keys, how="left", validate="one_to_one")
    details = details[[*IDS, "group_id", "source_group", "stage", *METRIC_COLS, *POS_COLS]]
    details = details.sort_values([*IDS, "stage"], kind="stable").reset_index(drop=True)
    if not details.loc[details.stage.eq("t0"), ["pos_total_variation", "depth_absolute_change"]].eq(0).all().all():
        raise ValueError("Nonzero structural drift at T0")
    report = {
        "lexical_stage_rows": int(details.bleu.notna().sum()),
        "lexical_chains": int(details.loc[details.stage.eq("t0")].bleu.notna().sum()),
        "lexical_scope": "Existing Update 1 complete Human-origin Yelp/XSum chains, four canonical paraphrasers",
    }
    return details, report


def mean_by_dataset_then_model(details: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Equal-weight datasets within each paraphraser/stage (descriptive means)."""
    within = details.groupby(["dataset", "paraphraser", "stage"], as_index=False)[columns].mean()
    return within.groupby(["paraphraser", "stage"], as_index=False)[columns].mean()


def plot_structural(summary: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for name, group in summary.groupby("paraphraser", sort=True):
        group = group.set_index("stage").reindex(STAGES)
        axes[0].plot(STAGES, group.pos_total_variation, marker="o", label=name)
        axes[1].plot(STAGES, group.depth_absolute_change, marker="o", label=name)
    axes[0].set_ylabel("POS total variation from T0 (0–1)")
    axes[1].set_ylabel("Mean absolute dependency-depth change")
    for ax in axes:
        ax.set_xlabel("Paraphrasing stage")
        ax.grid(alpha=.25)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Structural drift across seven datasets (dataset-balanced means)")
    fig.tight_layout(rect=[0, .13, 1, .94])
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_matched_comparison(details: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Same-document lexical and structural results, shown on separate scales."""
    matched = details.loc[details.bleu.notna()].copy()
    if matched.empty:
        raise ValueError("No documents with both lexical and structural measures")
    summary = mean_by_dataset_then_model(matched, ["bleu", "rougeL_f1", "pos_total_variation", "depth_absolute_change"])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("bleu", "BLEU overlap with T0"),
        ("rougeL_f1", "ROUGE-L F1 overlap with T0"),
        ("pos_total_variation", "POS total variation from T0"),
        ("depth_absolute_change", "Absolute dependency-depth change"),
    ]
    for ax, (column, title) in zip(axes.flat, panels):
        for name, group in summary.groupby("paraphraser", sort=True):
            group = group.set_index("stage").reindex(STAGES)
            ax.plot(STAGES, group[column], marker="o", label=name)
        ax.set_title(title)
        ax.set_xlabel("Paraphrasing stage")
        ax.grid(alpha=.25)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Same-chain lexical and structural changes: Human Yelp/XSum only")
    fig.tight_layout(rect=[0, .09, 1, .95])
    fig.savefig(output, dpi=180)
    plt.close(fig)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    root = args.root.resolve()
    input_dir = root / "data/processed"
    results_dir = root / "data/results/final"
    figures_dir = root / "figures/final"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    features = pd.read_pickle(input_dir / "update2_features.pkl")
    report = validate_alignment(features)
    chains_path = input_dir / "update2_chains.pkl"
    if chains_path.exists():
        validate_text_chains(pd.read_pickle(chains_path), features)
        report["text_chain_status"] = "verified complete T0–T3 texts"
    else:
        report["text_chain_status"] = "not available locally; stage alignment verified from features only"
    lexical = pd.read_csv(root / "data/results/update1_style_decay_scores.csv", low_memory=False)
    details, lexical_report = document_metrics(features, lexical)
    report.update(lexical_report)

    details.to_csv(results_dir / "style_audit_document_metrics.csv", index=False)
    structural = mean_by_dataset_then_model(details, ["pos_total_variation", "depth_absolute_change"])
    structural.to_csv(results_dir / "style_audit_structural_summary.csv", index=False)
    plot_structural(structural, figures_dir / "style_audit_structural_drift.png")
    matched_summary = plot_matched_comparison(details, figures_dir / "style_audit_lexical_structural_comparison.png")
    matched_summary.to_csv(results_dir / "style_audit_matched_comparison.csv", index=False)
    (results_dir / "style_audit_alignment.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    print(f"Style audit outputs: {results_dir} and {figures_dir}")


if __name__ == "__main__":
    main()

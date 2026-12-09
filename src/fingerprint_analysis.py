"""RQ3 follow-up: group-bootstrap CIs, permutation importance, class separability, T1-T3 persistence.

Run: python -m src.fingerprint_analysis                      (headline, seven settings -> data/results/final_all7)
     python -m src.fingerprint_analysis --classes canonical  (four canonical paraphrasers -> data/results/final)
"""
from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from src.authorship_attribution import FEATURES, POS_FEATURES, make_group_split
from src.multimodal_audit import FAMILY_COLORS, GRID, INK, INK_SECONDARY, STYLE_FEATURES
from src.paraphraser_fingerprint import CLASS_SETS, LABELS, class_labels, make_models, prepare_data

ROOT = Path(__file__).resolve().parent.parent
STAGES = ["t1", "t2", "t3"]
FEATURE_GROUPS = {
    "POS proportions (16, excl. PUNCT)": [f for f in POS_FEATURES if f != "pos_PUNCT"],
    "Punctuation (PUNCT share, rate)": ["pos_PUNCT", "punctuation_frequency"],
    "Sentence length (mean, variance)": ["sentence_length_mean", "sentence_length_variance"],
    "Lexical (TTR, word length)": ["type_token_ratio", "average_word_length"],
    "Dependency depth": ["dependency_depth"],
}
# T0-relative change features from the multimodal audit (optional input).
RELATIVE = (["bleu", "word_1gram_f1", "word_2gram_f1", "word_3gram_f1", "pos_1gram_f1", "pos_2gram_f1",
             "pos_3gram_f1", "dep_triple_f1", "pos_tv", "dependency_depth_absdiff", "sbert_cosine"]
            + [f"{f}_dist" for f in STYLE_FEATURES])
CHAIN_KEYS = ["dataset", "key", "source", "paraphraser", "stage"]


def metrics_from_confusion(counts: np.ndarray) -> dict[str, np.ndarray]:
    """Accuracy and macro-F1 from (..., k, k) confusion counts (rows = truth)."""
    counts = np.asarray(counts, dtype=float)
    tp = np.diagonal(counts, axis1=-2, axis2=-1)
    support, predicted = counts.sum(-1), counts.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted > 0, tp / predicted, 0.0)
        recall = np.where(support > 0, tp / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    return {"accuracy": tp.sum(-1) / counts.sum((-2, -1)), "macro_f1": f1.mean(-1)}


def bootstrap_ci(y, pred, groups, samples: int = 2000, seed: int = 42,
                 labels: list[str] = LABELS) -> dict[str, tuple[float, float, float]]:
    """Point estimate and 95% percentile interval, resampling group_id clusters."""
    index = {label: i for i, label in enumerate(labels)}
    codes, _ = pd.factorize(np.asarray(groups))
    per_group = np.zeros((codes.max() + 1, len(labels), len(labels)))
    true_codes = np.array([index[v] for v in y], dtype=np.intp)
    pred_codes = np.array([index[v] for v in pred], dtype=np.intp)
    np.add.at(per_group, (codes.astype(np.intp), true_codes, pred_codes), 1)
    point = metrics_from_confusion(per_group.sum(0))
    if samples <= 0:
        return {name: (float(point[name]), np.nan, np.nan) for name in point}
    rng = np.random.default_rng(seed)
    draws = {name: [] for name in point}
    for start in range(0, samples, 200):
        picks = rng.integers(0, len(per_group), size=(min(200, samples - start), len(per_group)))
        values = metrics_from_confusion(per_group[picks].sum(1))
        for name in draws:
            draws[name].append(values[name])
    result = {}
    for name in point:
        low, high = np.quantile(np.concatenate(draws[name]), [0.025, 0.975])
        result[name] = (float(point[name]), float(low), float(high))
    return result


def ci_row(y, pred, groups, samples, seed, labels: list[str] = LABELS) -> dict[str, float]:
    row = {}
    for name, (point, low, high) in bootstrap_ci(y, pred, groups, samples, seed, labels).items():
        row.update({name: point, f"{name}_ci_low": low, f"{name}_ci_high": high})
    return row


def permutation_importance(model, X: pd.DataFrame, y, groups: dict[str, list[str]], repeats: int = 10,
                           seed: int = 42, labels: list[str] = LABELS) -> pd.DataFrame:
    """Macro-F1 drop when a feature group is permuted jointly (correlated features move together)."""
    rng = np.random.default_rng(seed)
    base = f1_score(y, model.predict(X), labels=labels, average="macro", zero_division=0)
    rows = []
    for name, columns in groups.items():
        drops = []
        for _ in range(repeats):
            shuffled = X.copy()
            shuffled[columns] = X[columns].to_numpy()[rng.permutation(len(X))]
            drops.append(base - f1_score(y, model.predict(shuffled), labels=labels, average="macro", zero_division=0))
        rows.append({"feature": name, "n_features": len(columns), "importance_mean": float(np.mean(drops)),
                     "importance_std": float(np.std(drops, ddof=1)) if repeats > 1 else 0.0})
    return pd.DataFrame(rows).sort_values("importance_mean", ascending=False).reset_index(drop=True)


def class_separability(train: pd.DataFrame, test: pd.DataFrame, pred, features: list[str],
                       labels: list[str] = LABELS) -> pd.DataFrame:
    """Per class pair: standardized mean differences (train) vs. how often the pair is confused (test)."""
    matrix = confusion_matrix(test["label"], pred, labels=labels)
    rows = []
    for a, b in combinations(labels, 2):
        xa, xb = train.loc[train["label"].eq(a), features], train.loc[train["label"].eq(b), features]
        smd = ((xa.mean() - xb.mean()) / np.sqrt((xa.var() + xb.var()) / 2)).abs().sort_values(ascending=False)
        i, j = labels.index(a), labels.index(b)
        rows.append({
            "pair": f"{a} vs {b}", "max_abs_smd": smd.iloc[0], "top_feature": smd.index[0],
            "second_feature": smd.index[1], "mean_abs_smd": smd.mean(), "n_features_abs_smd_over_0_5": int((smd > 0.5).sum()),
            f"share_{a}_predicted_{b}": matrix[i, j] / matrix[i].sum(),
            f"share_{b}_predicted_{a}": matrix[j, i] / matrix[j].sum(),
            "pair_confusion_rate": (matrix[i, j] + matrix[j, i]) / (matrix[i].sum() + matrix[j].sum()),
        })
    return pd.DataFrame(rows).sort_values("pair_confusion_rate", ascending=False).reset_index(drop=True)


def recall_by_subgroup(test: pd.DataFrame, pred) -> pd.DataFrame:
    frame = test.assign(correct=np.asarray(pred) == test["label"].to_numpy())
    rows = []
    for column in ["dataset", "source_group"]:
        out = frame.groupby(["label", column])["correct"].agg(["mean", "size"]).reset_index()
        rows.append(out.rename(columns={column: "value", "mean": "recall", "size": "n"}).assign(dimension=column))
    return pd.concat(rows, ignore_index=True)[["label", "dimension", "value", "n", "recall"]]


def stage_transfer(frame: pd.DataFrame, feature_sets: dict[str, list[str]], samples: int, seed: int,
                   classes: str = "canonical") -> pd.DataFrame:
    """Random forest trained on one stage, tested on every stage; same key-disjoint split throughout."""
    labels = class_labels(classes)
    data = {s: prepare_data(frame, s, classes) for s in STAGES}
    train_ids, test_ids, _ = make_group_split(data["t1"], random_state=seed)
    rows = []
    for set_name, features in feature_sets.items():
        for train_stage in STAGES:
            train = data[train_stage][data[train_stage]["group_id"].isin(train_ids)]
            model = make_models(seed)["random_forest"].fit(train[features], train["label"])
            for test_stage in STAGES:
                test = data[test_stage][data[test_stage]["group_id"].isin(test_ids)]
                pred = model.predict(test[features])
                rows.append({"features": set_name, "train_stage": train_stage.upper(), "test_stage": test_stage.upper(),
                             "n_test": len(test), **ci_row(test["label"], pred, test["group_id"], samples, seed, labels)})
            print(f"[transfer] {set_name}: trained on {train_stage.upper()}", flush=True)
    return pd.DataFrame(rows)


def domain_transfer(data: pd.DataFrame, test_pred, train_ids, test_ids, samples: int, seed: int,
                    labels: list[str] = LABELS) -> pd.DataFrame:
    """Leave-one-dataset-out at T1 vs. the in-domain forest on the same test rows."""
    test_all = data[data["group_id"].isin(test_ids)].assign(in_domain=test_pred)
    rows = []
    for dataset in sorted(data["dataset"].unique()):
        train = data[data["group_id"].isin(train_ids) & data["dataset"].ne(dataset)]
        test = test_all[test_all["dataset"].eq(dataset)]
        pred = make_models(seed)["random_forest"].fit(train[FEATURES], train["label"]).predict(test[FEATURES])
        held = ci_row(test["label"], pred, test["group_id"], samples, seed, labels)
        own = bootstrap_ci(test["label"], test["in_domain"], test["group_id"], 0, seed, labels)
        rows.append({"held_out_dataset": dataset, "n_test": len(test), "in_domain_accuracy": own["accuracy"][0],
                     "in_domain_macro_f1": own["macro_f1"][0], **{f"held_out_{k}": v for k, v in held.items()}})
    return pd.DataFrame(rows)


def attach_relative(frame: pd.DataFrame, scores_path: Path) -> pd.DataFrame | None:
    if not scores_path.exists():
        print(f"[relative] {scores_path} not found; skipping T0-relative features", flush=True)
        return None
    scores = pd.read_parquet(scores_path, columns=CHAIN_KEYS + RELATIVE)
    merged = frame.assign(stage=frame["stage"].str.lower()).merge(scores, on=CHAIN_KEYS, how="left", validate="many_to_one")
    covered = merged.loc[merged["stage"].isin(STAGES), "sbert_cosine"].notna().mean()
    if covered < 0.999:
        raise ValueError(f"Multimodal scores cover only {covered:.1%} of T1-T3 rows")
    return merged


RELATIVE_GROUPS = {
    "23 linguistic features": FEATURES,
    "Lexical overlap with T0 (BLEU, word n-grams)": ["bleu", "word_1gram_f1", "word_2gram_f1", "word_3gram_f1"],
    "Structural change vs T0 (POS n-grams, dep triples, POS TV, depth)": [
        "pos_1gram_f1", "pos_2gram_f1", "pos_3gram_f1", "dep_triple_f1", "pos_tv", "dependency_depth_absdiff"],
    "SBERT cosine to T0": ["sbert_cosine"],
    "Style distance to T0 (5 features)": [f"{f}_dist" for f in STYLE_FEATURES],
}


def relative_followup(frame, train_ids, test_ids, base_pred, base_test, args, results: Path) -> None:
    """T1 forest with T0-relative features: grouped importance and per-class recall vs. the 23-feature forest."""
    data = prepare_data(frame, "t1", args.classes)
    train, test = data[data["group_id"].isin(train_ids)], data[data["group_id"].isin(test_ids)]
    columns = FEATURES + RELATIVE
    model = make_models(args.seed)["random_forest"].fit(train[columns], train["label"])
    pred = model.predict(test[columns])
    permutation_importance(model, test[columns], test["label"], RELATIVE_GROUPS, args.repeats, args.seed,
                           class_labels(args.classes)).to_csv(results / "rq3_relative_importance_groups.csv", index=False)
    base = pd.Series(np.asarray(base_pred) == base_test["label"].to_numpy()).groupby(base_test["label"].to_numpy()).mean()
    plus = pd.Series(pred == test["label"].to_numpy()).groupby(test["label"].to_numpy()).mean()
    pd.DataFrame({"recall_23_linguistic": base, "recall_with_t0_relative": plus}).rename_axis("label").reset_index().to_csv(
        results / "rq3_relative_class_recall.csv", index=False)


def _style(ax, axis: str = "x") -> None:
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK)


def plot_importance(single: pd.DataFrame, grouped: pd.DataFrame, output: Path, top: int = 15) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8), gridspec_kw={"width_ratios": [1.2, 1]})
    for ax, data, title in [(axes[0], single.head(top), f"Single features (top {top} of {len(single)})"),
                            (axes[1], grouped, "Feature groups, permuted jointly")]:
        data = data.iloc[::-1]
        y = np.arange(len(data))
        ax.barh(y, data["importance_mean"], xerr=data["importance_std"], color=FAMILY_COLORS["skin"], height=0.6,
                error_kw={"ecolor": INK_SECONDARY, "capsize": 2, "linewidth": 1})
        ax.set_yticks(y, data["feature"])
        for i, value in enumerate(data["importance_mean"]):
            ax.text(value + data["importance_std"].iloc[i] + 0.002, i, f"{value:.3f}", va="center", fontsize=8, color=INK_SECONDARY)
        ax.set_xlabel("Drop in held-out macro-F1 when permuted")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        _style(ax)
    fig.suptitle("RQ3: Which features carry the paraphraser fingerprint? (random forest, T1, group-held-out test set)",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def plot_transfer(transfer: pd.DataFrame, chance: float, output: Path, n_classes: int = len(LABELS)) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sets = list(dict.fromkeys(transfer["features"]))
    colors = [FAMILY_COLORS["skin"], FAMILY_COLORS["skeleton"], FAMILY_COLORS["meaning"]]
    fig, axes = plt.subplots(1, len(sets), figsize=(6.2 * len(sets), 4.6), sharey=True, squeeze=False)
    for ax, set_name in zip(axes[0], sets):
        part = transfer[transfer["features"].eq(set_name)]
        for color, (train_stage, rows) in zip(colors, part.groupby("train_stage", sort=True)):
            rows = rows.set_index("test_stage").reindex([s.upper() for s in STAGES])
            ax.errorbar(range(3), rows["accuracy"], yerr=[rows["accuracy"] - rows["accuracy_ci_low"],
                        rows["accuracy_ci_high"] - rows["accuracy"]], color=color, marker="o", markersize=7,
                        linewidth=2, capsize=3, label=f"trained on {train_stage}")
        ax.set_xticks(range(3), [s.upper() for s in STAGES])
        ax.set_xlabel("Test stage")
        ax.set_title(set_name, loc="left", color=INK, fontsize=10)
        _style(ax, "y")
    low, high = transfer["accuracy_ci_low"].min(), transfer["accuracy_ci_high"].max()
    axes[0][0].set_ylim(low - 0.02, high + 0.02)
    axes[0][0].set_ylabel("Held-out accuracy (95% group bootstrap CI)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle(f"RQ3: Does the paraphraser fingerprint persist through T2 and T3?\n"
                 f"({n_classes} classes; majority-baseline accuracy {chance:.2f})", x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/update2_features.pkl")
    parser.add_argument("--scores", type=Path, default=ROOT / "data/processed/update3_multimodal_scores.parquet")
    parser.add_argument("--results-dir", type=Path, default=None,
                        help="default: data/results/final_all7 (all7) or data/results/final (canonical)")
    parser.add_argument("--figures-dir", type=Path, default=None,
                        help="default: figures/final_all7 (all7) or figures/final (canonical)")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--classes", choices=sorted(CLASS_SETS), default="all7",
                        help="all7 (headline): all seven settings as separate classes; canonical: four settings, one per family")
    args = parser.parse_args(argv)
    folder = "final_all7" if args.classes == "all7" else "final"
    args.results_dir = args.results_dir or ROOT / "data/results" / folder
    args.figures_dir = args.figures_dir or ROOT / "figures" / folder
    results, figures = args.results_dir, args.figures_dir
    results.mkdir(parents=True, exist_ok=True)
    labels = class_labels(args.classes)

    frame = pd.read_pickle(args.input)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{args.input} must contain a DataFrame of stage records")
    data = prepare_data(frame, "t1", args.classes)
    train_ids, test_ids, _ = make_group_split(data, random_state=args.seed)
    train, test = data[data["group_id"].isin(train_ids)], data[data["group_id"].isin(test_ids)]

    rows, predictions = [], {}
    for name, model in make_models(args.seed).items():
        model.fit(train[FEATURES], train["label"])
        predictions[name] = model.predict(test[FEATURES])
        rows.append({"model": name, "n_test": len(test), "n_test_groups": test["group_id"].nunique(),
                     **ci_row(test["label"], predictions[name], test["group_id"], args.bootstrap_samples, args.seed,
                              labels)})
        if name == "random_forest":
            forest = model
    t1 = pd.DataFrame(rows)
    t1.to_csv(results / "rq3_t1_bootstrap.csv", index=False)
    print(t1.round(3).to_string(index=False), flush=True)

    single = permutation_importance(forest, test[FEATURES], test["label"], {f: [f] for f in FEATURES}, args.repeats,
                                    args.seed, labels)
    grouped = permutation_importance(forest, test[FEATURES], test["label"], FEATURE_GROUPS, args.repeats, args.seed,
                                     labels)
    single.to_csv(results / "rq3_permutation_importance.csv", index=False)
    grouped.to_csv(results / "rq3_permutation_importance_groups.csv", index=False)
    plot_importance(single, grouped, figures / "rq3_permutation_importance.png")

    rf_pred = predictions["random_forest"]
    separability = class_separability(train, test, rf_pred, FEATURES, labels)
    separability.to_csv(results / "rq3_class_separability.csv", index=False)
    recall_by_subgroup(test, rf_pred).to_csv(results / "rq3_recall_by_subgroup.csv", index=False)
    domains = domain_transfer(data, rf_pred, train_ids, test_ids, args.bootstrap_samples, args.seed, labels)
    domains.to_csv(results / "rq3_domain_transfer.csv", index=False)
    print(domains.round(3).to_string(index=False), flush=True)

    feature_sets = {"23 linguistic features": FEATURES}
    relative = attach_relative(frame, args.scores)
    if relative is not None:
        feature_sets["23 linguistic + 16 T0-relative change features"] = FEATURES + RELATIVE
        frame = relative
        relative_followup(frame, train_ids, test_ids, rf_pred, test, args, results)
    transfer = stage_transfer(frame, feature_sets, args.bootstrap_samples, args.seed, args.classes)
    transfer.to_csv(results / "rq3_stage_transfer.csv", index=False)
    chance = float(t1.loc[t1["model"].eq("majority_baseline"), "accuracy"].iloc[0])
    plot_transfer(transfer, chance, figures / "rq3_stage_persistence.png", len(labels))

    summary = {
        "classes": args.classes,
        "labels": labels,
        "split": "same group_id 80/20 split as src.paraphraser_fingerprint (seed, dataset-stratified)",
        "bootstrap": {"samples": args.bootstrap_samples, "cluster": "group_id", "interval": "percentile 95%"},
        "permutation_importance": {"model": "random_forest", "metric": "macro-F1 drop", "repeats": args.repeats},
        "t0_relative_features": relative is not None,
        "top_single_features": single.head(5)["feature"].tolist(),
        "most_confused_pair": separability.iloc[0]["pair"],
    }
    (results / "rq3_followup_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(grouped.round(4).to_string(index=False))
    print(separability[["pair", "pair_confusion_rate", "max_abs_smd", "mean_abs_smd", "top_feature"]].round(3).to_string(index=False))
    print(transfer[["features", "train_stage", "test_stage", "accuracy", "macro_f1"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

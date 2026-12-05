from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .authorship_attribution import (
    evaluate_stages,
    identify_identity_loss,
    make_group_split,
    build_classifier,
    FEATURES,
    unique_t0_origins,
    validate_feature_data,
)


def filter_paraphrasers(frame: pd.DataFrame, excluded: set[str]) -> pd.DataFrame:
    return frame.loc[~frame["paraphraser"].isin(excluded)].copy()


def _run_condition(
    frame: pd.DataFrame,
    condition: str,
    bootstrap_samples: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    train_ids, test_ids, _ = make_group_split(frame, random_state=random_state)
    train = unique_t0_origins(frame.loc[frame["group_id"].isin(train_ids)])
    model = build_classifier()
    model.fit(train[FEATURES], train["source_group"])
    metrics, _, predictions = evaluate_stages(
        model,
        frame,
        test_ids,
        bootstrap_samples=bootstrap_samples,
        random_state=random_state,
    )
    metrics.insert(0, "condition", condition)
    predictions["error"] = predictions["source_group"] != predictions["prediction"]
    error_rows = (
        predictions.groupby(
            ["stage", "dataset", "paraphraser"], dropna=False, as_index=False
        )
        .agg(
            n=("error", "size"),
            errors=("error", "sum"),
        )
    )
    error_rows["condition"] = condition
    error_rows["error_rate"] = error_rows["errors"] / error_rows["n"]
    summary = {
        "condition": condition,
        "excluded_paraphrasers": [],
        "n_rows": int(len(frame)),
        "n_groups": int(frame["group_id"].nunique()),
        "train_groups": len(train_ids),
        "test_groups": len(test_ids),
        **identify_identity_loss(metrics),
    }
    return metrics, error_rows, summary


def run_sensitivity(
    input_path: Path,
    results_dir: Path,
    bootstrap_samples: int = 2000,
    random_state: int = 42,
) -> dict[str, object]:
    frame = pd.read_pickle(input_path)
    frame["stage"] = frame["stage"].str.lower()
    validate_feature_data(frame)
    conditions = {
        "with_dipper_high": frame,
        "without_dipper_high": filter_paraphrasers(frame, {"Dipper(high)"}),
    }
    metric_frames = []
    error_frames = []
    summaries = []
    for name, condition_frame in conditions.items():
        metrics, errors, summary = _run_condition(
            condition_frame,
            name,
            bootstrap_samples,
            random_state,
        )
        metric_frames.append(metrics)
        error_frames.append(errors)
        if name == "without_dipper_high":
            summary["excluded_paraphrasers"] = ["Dipper(high)"]
        summaries.append(summary)
    results_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(metric_frames, ignore_index=True).to_csv(
        results_dir / "rq2_sensitivity_metrics.csv", index=False
    )
    pd.concat(error_frames, ignore_index=True).to_csv(
        results_dir / "rq2_error_analysis.csv", index=False
    )
    output = {
        "model": "class-balanced RBF-SVM (C=1.0)",
        "training_stage": "T0 only",
        "split_unit": "group_id",
        "random_state": random_state,
        "bootstrap_samples": bootstrap_samples,
        "conditions": summaries,
    }
    (results_dir / "rq2_sensitivity_summary.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    return output


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input", type=Path, default=root / "data/processed/update2_features.pkl"
    )
    parser.add_argument(
        "--results-dir", type=Path, default=root / "data/results/update2"
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--random-state", type=int, default=42)
    args = parser.parse_args()
    print(
        json.dumps(
            run_sensitivity(
                input_path=args.input,
                results_dir=args.results_dir,
                bootstrap_samples=args.bootstrap_samples,
                random_state=args.random_state,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

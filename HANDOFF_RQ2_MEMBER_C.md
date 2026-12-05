# RQ2 Member C Handoff

## Scope

This handoff covers source attribution and the identity trajectory analysis for RQ2. The analysis trains a classifier on T0 features only and evaluates it on T0, T1, T2, and T3. All train/test splits are performed by `group_id` to prevent paraphrase-chain leakage.

## Reproducibility

Place `update2_features.pkl` in `data/processed/`. The large `.pkl` files are intentionally ignored by Git and are available from the shared Google Drive link in `README.md`.

From the repository root:

```bash
python -m src.authorship_attribution
python -m src.identity_trajectory
python -m src.rq2_sensitivity
python -m pytest -q
```

`src.identity_trajectory` supports both older and newer scikit-learn versions by selecting the installed t-SNE iteration parameter automatically.

## Main outputs

- `data/results/update2/rq2_authorship_metrics.csv`: T0–T3 accuracy, balanced accuracy, precision, recall, macro F1, and bootstrap confidence intervals.
- `data/results/update2/rq2_authorship_summary.json`: model and split metadata, largest performance drop, and chance-level check.
- `data/results/update2/rq2_confusion_matrices.csv`: stage-wise confusion matrices.
- `data/results/update2/rq2_pca_embeddings.csv`: PCA identity-trajectory coordinates.
- `data/results/update2/rq2_tsne_embeddings.csv`: t-SNE identity-trajectory coordinates.
- `data/results/update2/rq2_identity_separation.csv`: Human/LLM PCA centroid distances by stage.
- `figures/update2/rq2_attribution_decay.png`: attribution performance decay curve.
- `figures/update2/rq2_pca_identity_trajectory.png`: PCA trajectory figure.
- `figures/update2/rq2_tsne_identity_trajectory.png`: t-SNE trajectory figure.

## Dipper(high) sensitivity analysis

`src/rq2_sensitivity.py` repeats the attribution experiment with all seven paraphraser variants and after excluding `Dipper(high)`. It writes:

- `data/results/update2/rq2_sensitivity_metrics.csv`
- `data/results/update2/rq2_sensitivity_summary.json`
- `data/results/update2/rq2_error_analysis.csv`
- `data/results/update2/rq2_error_analysis.md`

The maximum macro-F1 drop is T0→T1 in both conditions:

| Condition | Largest drop | Undetectable stage |
|---|---:|---|
| All variants | 0.140 | None |
| Excluding Dipper(high) | 0.112 | None |

The appropriate conclusion is gradual loss of source-attribution evidence, not a definitive point of no return. Dipper(high) creates the strongest early error pattern, especially for SciGen, TLDR, and Yelp.

## Notebook

`notebooks/06_update2_rq2_authorship.ipynb` contains the executed main analysis, Dipper(high) sensitivity table, stage metrics, error-analysis table, and final RQ2 interpretation. The notebook was executed successfully with no error outputs.

## Handoff notes

- Do not commit the large `.pkl` files unless the team changes the repository policy.
- When writing the report, cite the group-level split and bootstrap confidence intervals.
- Do not claim that T3 is at chance: the saved confidence intervals remain above balanced-accuracy chance for this experiment.
- Member D can use the PCA/t-SNE CSV files and figures directly for the dashboard and final synthesis.

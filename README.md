# Ship of Theseus: Computational Forensics

This repository studies how repeated paraphrasing changes writing style, semantic content, and source-identifying features from the original text (T0) to three successive rewrites (T1–T3). It includes the initial baselines from Project Update 1 and the expanded RQ1–RQ3 experiments for Project Update 2.

## Interactive dashboard

Run from the repository root with Python 3.12:

```bash
python -m pip install "streamlit>=1.50,<2" "pandas>=1.5,<3" "numpy>=1.23,<2" "pyarrow>=14,<22"
python -m streamlit run streamlit_app.py
```

The app uses tracked Parquet, CSV and figure files and runs without model downloads
or large processed pickles. Select a dataset, paraphraser and document to compare
T0 with T3, inspect sentence entailment and follow drift across all four stages.
Curated examples, the pooled RQ1–RQ3 results and the team synthesis are available
in the app. The Identity trajectory tab includes downloadable PCA, t-SNE and
centroid-distance CSVs from `data/results/update2/`.


## Team Members

- Chuwei Cai
- Xiaoyan Cai
- Chuwei Du
- Lexin Yi

## Research Questions

### RQ1 — Style vs. Content Decay

Which linguistic “planks” are replaced first? We compare changes in lexical
overlap, semantic similarity, and lightweight stylistic features from T0 to T3.

### RQ2 — Point of No Return

At what iteration does a text lose its original authorial identity? We train a
Human-vs.-LLM classifier on T0 and test it on held-out T0–T3 data, then compare
how much performance drops at each paraphrasing step.

### RQ3 — Paraphraser Fingerprints

Do ChatGPT, PaLM, Pegasus, and Dipper leave distinguishable linguistic traces?


## Project Overview

We use the [Ship of Theseus Paraphrased Corpus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus) across **7 datasets**, with Human and LLM original sources and **7 paraphraser configurations**.

- **132,659** complete T0–T3 chains; **530,636** text-version records.
- **23 linguistic features:** 17 POS proportions, dependency depth, and 5 stylometric features.
- **RQ1:** Lexical/semantic retention, POS-frequency and POS-distribution changes, dependency-depth drift.
- **RQ2:** Human-vs.-LLM source attribution across T0–T3 and PCA/t-SNE identity trajectories.
- **RQ3:** Initial T1 paraphraser classification (ChatGPT, PaLM, Dipper, Pegasus).

## Setup

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

Download [`update2_chains.pkl` and `update2_features.pkl` from Google Drive](https://drive.google.com/drive/folders/1ju91YAi1wfuECSzvz9RfPeho32v66HiC?usp=sharing), then place both in `data/processed/`. Raw and large processed datasets are not stored in GitHub.

## Run the Notebooks

Open the `notebooks/` folder in VS Code or Jupyter, select the project's Python environment as the kernel, and run in order:

| Notebook | Purpose |
|---|---|
| `04_update2_data_preparation.ipynb` | Validate T0–T3 chains and extracted features |
| `05_update2_rq1_style_analysis.ipynb` | RQ1: POS frequencies/drift, dependency depth, Human vs. LLM |
| `06_update2_rq2_authorship.ipynb` | RQ2: Train on T0; evaluate attribution on T0–T3 |
| `07_update2_rq2_identity_trajectory.ipynb` | RQ2: PCA and t-SNE visualizations |
| `08_update2_rq3_fingerprints.ipynb` | RQ3: Classifiers, confusion matrices, and feature analysis |

Notebooks `01`–`03` contain earlier baseline and linguistic-audit work; they are not prerequisites when using the downloaded Update 2 files.

Alternatively, run the RQ2–RQ3 modules from the repository root:

```bash
python -m src.authorship_attribution
python -m src.identity_trajectory
python -m src.rq2_sensitivity
python -m src.paraphraser_fingerprint
```

The RQ2 sensitivity run compares source attribution with and without
`Dipper(high)` and writes `rq2_sensitivity_metrics.csv`,
`rq2_sensitivity_summary.json`, and `rq2_error_analysis.csv` under
`data/results/update2/`. The written interpretation is in
`data/results/update2/rq2_error_analysis.md`.

## Update 3 — RQ1 Multi-Modal Similarity Audit

`src/multimodal_audit.py` compares every rewrite (T1–T3) with its own T0 across all 132,659 chains. It uses four families of measures:

- **Skin (vocabulary):** BLEU, plus word 1/2/3-gram overlap.
- **Skeleton (structure):** POS 1/2/3-gram overlap, dependency-triple overlap, POS-distribution drift, and dependency-depth change.
- **Meaning:** SBERT cosine (`all-MiniLM-L6-v2`).
- **Style:** the five stylometric features.

ROUGE-L and BERTScore are computed on a stratified sample. Each departure is divided by the departure between two unrelated originals from the same dataset, so all metrics share one scale: 0 means identical to T0, 1 means as different as an unrelated text.

```bash
python -m src.multimodal_audit --limit-origins 60   # quick check, writes *_sample outputs
python -m src.multimodal_audit                      # full run (≈1–1.5 h on an 8-core laptop; cached and resumable)
```

Outputs:

- `data/results/update3/multimodal_*.csv` — summaries, fragility rankings, chance baselines, metadata.
- `figures/update3/fragility_ranking.png` and `skeleton_vs_skin.png`.
- `data/dashboard/sample.parquet` and `schema.json` — the input for the Streamlit app.
- `data/processed/update3_multimodal_scores.parquet` — per-chain scores. This file is gitignored; [download it from Google Drive](https://drive.google.com/file/d/1quHoTBondsxEUSRRqofGa8FIp1DiuVRl/view?usp=sharing) (41 MB) into `data/processed/`, or rebuild it with the full run above.

## Outputs

- `data/results/update2/` — RQ1–RQ3 CSV/JSON results.
- `figures/update2/` — POS, dependency-depth, attribution, PCA/t-SNE, and classifier figures.
- `docs/update2_rq3_fingerprint.md` — RQ3 method and findings.
- `data/results/update1_*.csv` and `figures/update1_*.png` — original lexical/semantic baselines.

Notebook 05 also exports `pos_tag_frequency_by_stage.csv` and `pos_tag_signed_changes.png` from its POS-frequency section.

## Rebuild Data (Optional)

To regenerate the shared Update 2 pickle files, place all seven raw CSVs in `data/raw/paraphrased_datasets/` (named `<dataset>_paraphrased.csv`) and run:

```bash
python -m src.chain_alignment
python -m src.stylometry
```

Full feature extraction may be time-consuming. To run automated checks:

```bash
python -m pytest -q
```

## Final Project: Style Audit Handoff

Place `update2_features.pkl` and `update3_multimodal_scores.parquet` in
`data/processed/` (see the Update 3 download link above), then run:

```bash
python -m src.final_style_audit
```

This checks T0–T3 feature alignment and matches the full-corpus lexical scores
for all 132,659 chains (T1–T3) to the same documents' POS and dependency-depth
features. It creates `data/results/final/style_audit_document_metrics.csv`, two
small summary CSVs, an alignment report, and two figures in `figures/final/`.
The lexical/structural comparison uses BLEU and word unigram F1, both available
for the full corpus; ROUGE-L is retained in the document-level output where
available but is too sparse for this full-corpus figure. T0 lexical overlap is
the self-comparison baseline of 1. The full document-level CSV is ignored by
Git because it is large; regenerate it from the shared input files. If
`data/processed/update2_chains.pkl` is also present, the command additionally
checks all four text versions and their exact coverage.

## Final Project: Meaning Audit (RQ1)

Checks whether meaning survives to T3 with sentence-level NLI
(`cross-encoder/nli-deberta-v3-large`) in both directions: T0 ⇒ Tg (no added
content) and Tg ⇒ T0 (no dropped content). It runs on the 294 dashboard chains
from `data/dashboard/sample.parquet`, plus 210 unrelated same-dataset T0 pairs
as the chance level, so no Drive download is needed. It takes about 20 minutes
on a CUDA GPU.

```bash
python -m src.meaning_audit
```

Outputs:

- `data/results/final/meaning_summary.csv`: SBERT, BERTScore, BLEU and NLI by paraphraser, source and stage, with group-bootstrap 95% CIs.
- `meaning_pair_scores.csv`, `meaning_metric_agreement.csv`, `meaning_examples.csv` and `family_decay_canonical.csv` in the same folder.
- `figures/final/meaning_vs_iteration.png` and `style_vs_meaning_decay.png`.
- `data/dashboard/meaning_scores.parquet` (join on `chain_id` + `stage`), `meaning_examples.parquet` and `meaning_schema.json` for the Streamlit app.

## Final Project: Raw-Corpus Check

With the raw CSVs in `data/raw/paraphrased_datasets/`, this measures how often a
first rewrite shares almost no vocabulary with its original:

```bash
python -m src.corpus_checks
```

It writes `data/results/final/raw_t1_overlap.csv`. Dipper(high) T1 has word
Jaccard < 0.1 with its T0 for 16–88% of documents, depending on the dataset.
Every other setting is at most 3%. These texts are unrelated rewrites in the
released corpus, not an alignment error, so treat Dipper(high) as content
replacement rather than paraphrase.

## Final Project: RQ3 Follow-up

With `data/processed/update2_features.pkl` available, run:

```bash
python -m src.fingerprint_analysis
```

This adds four analyses to the RQ3 classifier, using the same key-disjoint
split as `src.paraphraser_fingerprint`:

- group-bootstrap CIs for accuracy and macro-F1;
- random-forest permutation importance for single features and for jointly permuted feature groups;
- class-pair separability against confusion rates, which explains the PaLM errors;
- train/test transfer across T1–T3;
- leave-one-dataset-out tests at T1.

If `data/processed/update3_multimodal_scores.parquet` exists ([Google Drive](https://drive.google.com/file/d/1quHoTBondsxEUSRRqofGa8FIp1DiuVRl/view?usp=sharing)),
it also tests the T0-relative change features from the multimodal audit. Outputs go to
`data/results/final/rq3_*.csv`, `figures/final/rq3_permutation_importance.png`
and `figures/final/rq3_stage_persistence.png`.

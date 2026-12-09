# Tracing Authorial Identity Through Iterative Paraphrasing

CS6120 Natural Language Processing, Team 4: Chuwei Cai, Xiaoyan Cai, Chuwei Du, Lexin Yi

When a machine paraphrases a text three times in a row, what is left of the
original? Using the Ship of Theseus Paraphrased Corpus, we measure how each
rewrite (T1–T3) changes the original text's (T0) wording, grammatical structure,
style and meaning. We also test whether a classifier can still tell where the
original came from, and whether the paraphrasing system leaves a fingerprint of
its own.

**Main finding:** the words change first, the grammar bends less, and the
meaning mostly survives. As the original source's signal fades, the
paraphraser's signal grows. Authorship splits: the content stays with the
original writer, while the style increasingly belongs to the paraphraser.

- Paper: [`paper/Tracing_Authorial_Identity_Through_Iterative_Paraphrasing.pdf`](paper/Tracing_Authorial_Identity_Through_Iterative_Paraphrasing.pdf)
- Dashboard: `streamlit run streamlit_app.py` (see [Interactive dashboard](#interactive-dashboard))

## Research questions

| | Question | Approach |
|---|---|---|
| RQ1 | Which linguistic "planks" are replaced first, and does the meaning survive to T3? | Compare every rewrite with its own T0 on vocabulary, structure, style and meaning; check meaning with sentence-level entailment |
| RQ2 | At which rewrite does the original source (Human or LLM) become undetectable? | Train a classifier on T0 only, test it on T0–T3, and track the human–LLM gap in style space (the Identity Trajectory) |
| RQ3 | Do ChatGPT, PaLM, Dipper and Pegasus leave distinguishable fingerprints? | Four-way paraphraser classification at T1, T2 and T3 |

## Data

We use the [Ship of Theseus Paraphrased Corpus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus)
(Tripto et al., ACL 2024):

- **7 domains:** CMV, ELI5, SciGen, TLDR, WP, XSum and Yelp.
- **Original (T0) source:** Human, or one of six LLM families (OpenAI, PaLM,
  LLaMA, BigScience, Tsinghua, Eleuther-AI).
- **4 paraphraser families in 7 settings:** ChatGPT, PaLM, Dipper (standard,
  low, high) and Pegasus (slight, full). The four *canonical* paraphrasers are
  ChatGPT, PaLM, standard Dipper and Pegasus(full).
- **132,659 complete T0–T3 chains** (530,636 texts) after aligning versions and
  keeping only complete chains; 74,643 of them use the canonical paraphrasers.

Each text is described by **23 linguistic features**: 17 POS-tag proportions,
mean dependency depth, and 5 stylometric measures (type–token ratio, mean
sentence length, sentence-length variance, punctuation per 100 words and
average word length).

Dipper(high) often replaces the content instead of paraphrasing it: 16–88% of
its T1 rewrites (depending on the domain) share fewer than 10% of their words
with T0, against at most 3% for every other setting. We report it separately.

## Results

### RQ1: vocabulary goes first, meaning last

![Departure from T0 by measure family across T0–T3](figures/final/style_vs_meaning_decay.png)

Each rewrite is compared with its own T0 on a common scale: 0 means identical
to T0 and 1 means as different as an unrelated text from the same domain.

- **The first rewrite does most of the change:** 69–89% of the T3 departure is
  already there at T1.
- **Vocabulary changes most.** At T3, vocabulary has moved 0.71 of the way to an
  unrelated text, style 0.67 and grammatical structure 0.61. Word n-grams change
  more than POS n-grams of the same order.
- **Meaning changes least:** 0.20 by SBERT. In a sentence-level entailment
  check (DeBERTa NLI, both directions), 70% of 168 canonical T3 rewrites keep
  the meaning, against 3% of unrelated pairs.
- **Embedding similarity can hide meaning loss.** Pegasus drops content, and
  standard Dipper contradicts 24% of its T3 sentences, while SBERT similarity
  stays high.

### RQ2: the source fades but stays detectable

![Held-out performance of the T0-trained Human-vs-LLM classifier](figures/update2/rq2_attribution_decay.png)

An RBF-kernel SVM trained on T0 features to tell Human from LLM sources reaches
80.0% balanced accuracy on held-out T0, then 66.9% at T1, 64.6% at T2 and 63.1%
at T3.

- **The biggest loss is at the first rewrite:** macro-F1 drops by 0.140 from T0
  to T1, and by only 0.018 from T1 to T3.
- **No point of no return through T3:** the T3 95% interval [62.0%, 64.2%] is
  still above 50% chance.

**Identity Trajectory.** In a PCA projection of the 23 features, one rewrite
removes about half of the distance between the average human-sourced and the
average LLM-sourced text (53% left at T1). T2 and T3 change it little (51% left
at T3). Individual texts overlap heavily at every stage (see the t-SNE view in
the dashboard), so this is a difference between group averages.

![Share of the T0 human–LLM style gap left at each stage](figures/final/rq2_identity_gap.png)

### RQ3: paraphraser fingerprints get stronger

![Four-way paraphraser accuracy for every train/test stage](figures/final/rq3_stage_persistence.png)

A random forest that sees only the rewrite's 23 features identifies the
paraphraser for 64.0% of T1 texts, 68.9% at T2 and 72.3% at T3. The majority
baseline is 25.9%.

- **PaLM is the hardest to identify.** It is often labeled ChatGPT or Dipper,
  because it changes the grammar least and keeps the most wording.
- **Style features matter most:** average word length, mean sentence length and
  punctuation rank highest.
- **With access to the original,** adding 16 T0-relative change features raises
  T1 accuracy to 85.4%.

### What it means

The original source's signal weakens (RQ2) while the paraphraser's grows (RQ3),
and the meaning largely survives (RQ1). A T3 text therefore has two authors in
different senses: the original writer remains the author of its ideas, and the
last paraphraser becomes the author of its style. Stylometric attribution on
rewritten text tends to find the most recent rewriter, not the originator.

**Limitations.** The results come from one English corpus with four paraphraser
families. "Author" means the Human or LLM source category, not an individual
writer. The meaning check covers 294 chains and relies on one NLI model. See
the paper for the full discussion.

## Interactive dashboard

Run from the repository root with Python 3.12:

```bash
python -m pip install "streamlit>=1.50,<2" "pandas>=1.5,<3" "numpy>=1.23,<2" "pyarrow>=14,<22"
python -m streamlit run streamlit_app.py
```

The app reads only files tracked in this repository, so it needs no model
downloads or large data files.

- **Compare documents:** pick a dataset, a paraphraser and one of 294 chains (or
  one of 26 curated examples) to see T0 next to T3, sentence-level entailment
  results, and a style-drift chart across T0–T3.
- **Experiment results:** the pooled RQ1–RQ3 results.
- **Identity trajectory:** how much of the human–LLM style gap is left at each
  stage, with the t-SNE view of individual texts and the data behind both.
- **Conclusion:** our takeaways.

### Identity Trajectory data

| File | Contents |
|---|---|
| `data/results/update2/rq2_pca_embeddings.csv` | PCA coordinates for each of 3,020 documents, by source (Human or LLM) and stage (T0–T3), averaged over the document's versions and marked train or test |
| `data/results/update2/rq2_tsne_embeddings.csv` | t-SNE coordinates of 2,800 sampled texts |
| `data/results/update2/rq2_identity_separation.csv` | Human and LLM centroids and the distance between them at each stage |
| `data/results/final/rq2_identity_gap.csv` | Share of the T0 gap left at each stage, next to the classifier's edge over chance |

## Reproducing the results

### Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

### Data

The raw corpus and the large processed files are not stored in GitHub. Either
download them or rebuild them.

- **Download:** get [`update2_chains.pkl` and `update2_features.pkl`](https://drive.google.com/drive/folders/1ju91YAi1wfuECSzvz9RfPeho32v66HiC?usp=sharing)
  and [`update3_multimodal_scores.parquet`](https://drive.google.com/file/d/1quHoTBondsxEUSRRqofGa8FIp1DiuVRl/view?usp=sharing)
  (41 MB), and place them in `data/processed/`.
- **Rebuild:** put the seven raw CSVs from the corpus repository in
  `data/raw/paraphrased_datasets/` as `<dataset>_paraphrased.csv`, then run:

  ```bash
  python -m src.chain_alignment    # complete T0–T3 chains -> data/processed/update2_chains.pkl
  python -m src.stylometry         # 23 features -> data/processed/update2_features.pkl (slow)
  ```

  `update3_multimodal_scores.parquet` is written by the full RQ1 similarity
  audit below.

With the raw CSVs in place, `python -m src.corpus_checks` runs the Dipper(high)
overlap check and writes `data/results/final/raw_t1_overlap.csv`.

The exploratory notebook `03_linguistic_audit.ipynb` and `src/ner_stability.py`
also need [`paired_all.pkl`](https://drive.google.com/file/d/19V_df0vA-gSeNCo8XYq3gnv0LH-qM5ln/view?usp=sharing)
(18,049 aligned T0–T1 pairs) in `data/processed/`. The results above do not use it.

### Experiments

Run from the repository root, in this order. "Chains" and "features" are the two
`.pkl` files above; "scores" is the `.parquet` file.

| Step | Command | Needs | Main outputs |
|---|---|---|---|
| RQ1 similarity audit | `python -m src.multimodal_audit` | chains, features | `data/results/update3/multimodal_*.csv`, `figures/update3/`, dashboard data in `data/dashboard/`, scores |
| RQ1 meaning audit | `python -m src.meaning_audit` | tracked dashboard data only | `data/results/final/meaning_*.csv`, `figures/final/style_vs_meaning_decay.png`, `meaning_vs_iteration.png` |
| RQ1 structure vs. vocabulary | `python -m src.final_style_audit` | features, scores | `data/results/final/style_audit_*`, `figures/final/style_audit_*.png` |
| RQ2 attribution | `python -m src.authorship_attribution` | features | `data/results/update2/rq2_authorship_*`, `figures/update2/rq2_attribution_decay.png` |
| RQ2 without Dipper(high) | `python -m src.rq2_sensitivity` | features | `data/results/update2/rq2_sensitivity_*`, `rq2_error_analysis.csv` |
| RQ2 Identity Trajectory | `python -m src.identity_trajectory` | features | PCA and t-SNE data in `data/results/update2/`, figures in `figures/update2/` |
| RQ2 gap figure | `python -m src.identity_gap_figure` | saved RQ2 results | `data/results/final/rq2_identity_gap.csv`, `figures/final/rq2_identity_gap.png` |
| RQ3 classifiers | `python -m src.paraphraser_fingerprint` | features | `data/results/update2/rq3_*`, confusion matrices in `figures/update2/` |
| RQ3 follow-up | `python -m src.fingerprint_analysis` | features (scores for the T0-relative condition) | `data/results/final/rq3_*.csv`, `figures/final/rq3_*.png` |

The full similarity audit takes about 1–1.5 hours on an 8-core laptop and can
resume after an interruption; `--limit-origins 60` runs a quick check that writes
`*_sample` outputs instead. The meaning audit downloads
`cross-encoder/nli-deberta-v3-large` and takes about 20 minutes on a CUDA GPU.

The notebooks in `notebooks/` walk through the same analyses interactively:
`04` data preparation, `05` RQ1 style features, `06` RQ2 attribution, `07` RQ2
Identity Trajectory and `08` RQ3. Notebooks `01`–`03` are exploratory.

### Tests

```bash
python -m pytest -q
```

## Repository layout

```text
streamlit_app.py   interactive dashboard
src/               analysis code, one module per step above
data/results/      result tables (CSV and JSON)
data/dashboard/    precomputed data for the dashboard
figures/           figures
notebooks/         notebooks
paper/             final paper
tests/             automated tests
```

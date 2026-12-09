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
paraphraser's signal grows. Content and style come apart: much of the content
remains traceable to the original writer, while the linguistic form
increasingly reflects the paraphraser.

- Paper: [`paper/Tracing_Authorial_Identity_Through_Iterative_Paraphrasing.pdf`](paper/Tracing_Authorial_Identity_Through_Iterative_Paraphrasing.pdf) (LaTeX source and figures in [`paper/`](paper/), see [Paper source](#paper-source))
- Dashboard: `streamlit run streamlit_app.py` (see [Interactive dashboard](#interactive-dashboard))

## Research questions

| | Question | Approach |
|---|---|---|
| RQ1 | Which linguistic "planks" are replaced first, and does the meaning survive to T3? | Compare every rewrite with its own T0 on vocabulary, structure, style and meaning; check meaning with sentence-level entailment |
| RQ2 | At which rewrite does the original source (Human or LLM) become undetectable? | Train a classifier on T0 only, test it on T0–T3, and track the human–LLM gap in style space (the Identity Trajectory) |
| RQ3 | Do the paraphrasers leave distinguishable fingerprints? | Seven-way classification of the paraphraser setting at T1, T2 and T3 |

## Data

We use the [Ship of Theseus Paraphrased Corpus](https://github.com/tripto03/Ship_of_theseus_paraphrased_copus)
(Tripto et al., ACL 2024):

- **7 domains:** CMV, ELI5, SciGen, TLDR, WP, XSum and Yelp.
- **Original (T0) source:** Human, or one of six LLM families (OpenAI, PaLM,
  LLaMA, BigScience, Tsinghua, Eleuther-AI).
- **4 paraphraser families in 7 settings:** ChatGPT, PaLM, Dipper (standard,
  low, high) and Pegasus (slight, full). All results use the seven settings;
  the four *canonical* paraphrasers (ChatGPT, PaLM, standard Dipper and
  Pegasus(full)) serve as a robustness check.
- **132,659 complete T0–T3 chains** (530,636 texts) after aligning versions and
  keeping only complete chains; 74,643 of them use the canonical paraphrasers.

Each text is described by **23 linguistic features**: 17 POS-tag proportions,
mean dependency depth, and 5 stylometric measures (type–token ratio, mean
sentence length, sentence-length variance, punctuation per 100 words and
average word length).

Dipper(high) often replaces the content instead of paraphrasing it: 16–88% of
its T1 rewrites (depending on the domain) have a word-set Jaccard similarity
below 0.1 with T0, against at most 3% for every other setting. It stays in the pooled
results, and we also report it separately.

## Results

### RQ1: vocabulary and style go first, meaning last

![Departure from T0 by measure family across T0–T3, all seven settings](figures/final_all7/style_vs_meaning_decay.png)

Each rewrite is compared with its own T0 on a common scale: 0 means identical
to T0 and 1 means as different as an unrelated text from the same domain.
Results pool all 132,659 chains from the seven settings.

- **The first rewrite does most of the change:** 65–84% of the T3 departure is
  already there at T1.
- **Vocabulary and style change most.** At T3, style has moved 0.68 of the way
  to an unrelated text, vocabulary 0.67 and grammatical structure 0.63. Word
  n-grams change more than POS n-grams of the same order. For the four canonical
  paraphrasers alone, vocabulary leads clearly (0.71, style 0.67, structure 0.61).
- **Meaning changes least:** 0.30 by SBERT (0.20 for the canonical four;
  Dipper(high) raises the pooled value). In a sentence-level entailment check
  (DeBERTa NLI, both directions), 70% of 294 T3 rewrites keep the meaning,
  against 3% of unrelated pairs: from 98% for Dipper(low) to 17% for Dipper(high).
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

![Seven-way paraphraser accuracy for every train/test stage](figures/final_all7/rq3_stage_persistence.png)

A random forest that sees only the rewrite's 23 features identifies which of
the seven settings produced 48.5% of T1 texts, 52.9% at T2 and 55.6% at T3. The
majority baseline is 14.6%. With the four canonical paraphrasers as classes,
accuracy rises from 64.0% to 72.3% (baseline 25.9%).

- **Light rewriters are the hardest to identify.** Dipper(low), Pegasus(slight)
  and PaLM (recall 22–29%) keep the most wording, so their rewrites still look
  like the original. Settings of one paraphraser are often confused with each
  other; counting the right paraphraser at another setting as correct gives 63%.
- **Style features matter most:** average word length, mean sentence length and
  punctuation rank highest.
- **With access to the original,** adding 16 T0-relative change features raises
  T1 accuracy to 82.1%, and the light settings become easy to spot
  (Pegasus(slight) recall 25% to 93%).

### What it means

The original source's signal weakens (RQ2) while the paraphraser's grows (RQ3),
and the meaning largely survives (RQ1). Iterative rewriting weakens
original-source signals while strengthening paraphraser-specific linguistic
signals. Substantial content continuity can coexist with replacement of
linguistic form, suggesting that content provenance and stylistic provenance
should be assessed separately. Every rewrite in a chain uses the same
paraphraser setting, so we cannot test whether a later, different paraphraser
overrides an earlier one's fingerprint.

**Limitations.** The results come from one English corpus with four paraphraser
families in seven settings. "Author" means the Human or LLM source category, not an individual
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
- **RQ1 · Layer drift:** departure of vocabulary, structure, style and meaning,
  every metric in detail, and entailment at T3 by paraphraser setting.
- **RQ2 · Source attribution:** source-classifier accuracy by stage and by
  setting, then the identity trajectory (how much of the human–LLM style gap is
  left at each stage, the t-SNE view of individual texts and the data behind both).
- **RQ3 · Paraphraser fingerprints:** paraphraser-identification accuracy by stage.
- **Conclusion:** our takeaways.

The RQ1 and RQ3 tabs show all seven paraphraser settings, as in the paper
(results in `data/results/final_all7/`). The four-paraphraser robustness check
is kept only in the results folders (see `--classes canonical` below).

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
| RQ1 meaning audit | `python -m src.meaning_audit` | tracked dashboard data only | `data/results/final/meaning_*.csv`, `figures/final/meaning_vs_iteration.png`, canonical-only `style_vs_meaning_decay.png` |
| RQ1 headline (all 7 settings) | `python -m src.rq1_all_settings` | saved RQ1 summaries | `data/results/final_all7/` (`family_decay_all7.csv`, `meaning_nli_t3_all7.csv`, `rq1_all7_summary.json`, ...), `figures/final_all7/` |
| RQ1 structure vs. vocabulary | `python -m src.final_style_audit` | features, scores | `data/results/final/style_audit_*`, `figures/final/style_audit_*.png` |
| RQ2 attribution | `python -m src.authorship_attribution` | features | `data/results/update2/rq2_authorship_*`, `figures/update2/rq2_attribution_decay.png` |
| RQ2 without Dipper(high) | `python -m src.rq2_sensitivity` | features | `data/results/update2/rq2_sensitivity_*`, `rq2_error_analysis.csv` |
| RQ2 Identity Trajectory | `python -m src.identity_trajectory` | features | PCA and t-SNE data in `data/results/update2/`, figures in `figures/update2/` |
| RQ2 gap figure | `python -m src.identity_gap_figure` | saved RQ2 results | `data/results/final/rq2_identity_gap.csv`, `figures/final/rq2_identity_gap.png` |
| RQ3 classifiers (seven-way) | `python -m src.paraphraser_fingerprint` | features | `data/results/final_all7/rq3_*`, confusion matrices in `figures/final_all7/` |
| RQ3 follow-up (seven-way) | `python -m src.fingerprint_analysis` | features (scores for the T0-relative condition) | `data/results/final_all7/rq3_*.csv`, `figures/final_all7/rq3_*.png` |
| RQ3 canonical check | add `--classes canonical` to both RQ3 commands | features, scores | `data/results/update2/rq3_*` and `data/results/final/rq3_*`, figures in `figures/update2/` and `figures/final/` |

The full similarity audit takes about 1–1.5 hours on an 8-core laptop and can
resume after an interruption; `--limit-origins 60` runs a quick check that writes
`*_sample` outputs instead. The meaning audit downloads
`cross-encoder/nli-deberta-v3-large` and takes about 20 minutes on a CUDA GPU.

The RQ3 scripts default to seven classes, one per paraphraser setting;
`--classes canonical` uses the four canonical paraphrasers on the same document
split. Run the
RQ3 scripts one at a time: two at once oversubscribe the CPU and each slows down
many times over (alone, the seven-way classifiers take under a minute and the
follow-up a few minutes on an 8-core laptop).

The notebooks in `notebooks/` walk through parts of the analysis interactively:
`04` data preparation, `05` RQ1 structural and stylometric drift by paraphraser
setting, `06` RQ2 attribution, `07` RQ2 Identity Trajectory and `08` the
seven-way RQ3 classifiers (set `CLASSES = "canonical"` in it for the four-class
run). The RQ1 similarity and meaning audits and the RQ3 follow-up run only as the
scripts above. Notebooks `01`–`03` are exploratory.

### Tests

```bash
python -m pytest -q
```

### Paper source

`paper/Tracing_Authorial_Identity_Through_Iterative_Paraphrasing.tex` is the
LaTeX source of the submitted PDF (ACM `sigconf` template). Run `pdflatex` twice
inside `paper/` (`acmart` and `pgfplots` come with TeX Live and Overleaf); it
reads its figures from `paper/figures/`. These are copies of the files in
`figures/final_all7/`, `figures/final/` and `figures/update2/`, except
`rq2_attribution_decay.pdf`, a compact version of the RQ2 attribution plot made
for the paper (balanced accuracy and macro-F1 only).

## Repository layout

```text
streamlit_app.py   interactive dashboard
src/               analysis code, one module per step above
data/results/      result tables (CSV and JSON)
data/dashboard/    precomputed data for the dashboard
figures/           figures
notebooks/         notebooks
paper/             final paper: PDF, LaTeX source and figures
tests/             automated tests
```

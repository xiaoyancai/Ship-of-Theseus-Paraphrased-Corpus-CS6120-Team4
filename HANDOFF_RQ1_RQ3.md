# RQ1 Meaning Audit & RQ3 Analysis Handoff

Dec 3, 2026 · Chuwei Cai

The RQ1 meaning audit and the RQ3 follow-up are finished and pushed to `final` (commit `2e4849e`). Code, results, figures and examples are ready for the paper, the dashboard and the slides.

## Key findings

Vocabulary is replaced first and meaning last. The rewriting system's fingerprint gets stronger with every rewrite, even as the original source's signal fades.

**RQ1: which planks go first** (4 canonical paraphrasers, all 132,659 chains). Departure from T0 at T3 is on a scale where 0 = identical and 1 = an unrelated same-domain text.

| Family | T1 | T3 |
| --- | --- | --- |
| Skin (vocabulary) | 0.59 | 0.71 |
| Style (stylometry) | 0.55 | 0.67 |
| Skeleton (POS / dependency) | 0.48 | 0.61 |
| Meaning, NLI (294-chain sample) | 0.26 | 0.36 |
| Meaning, SBERT | 0.14 | 0.20 |

- 69–89% of the T0→T3 change already happens at T1.
- The skeleton is more stable than the vocabulary at every n-gram order (T3 word vs POS: unigrams 0.55 vs 0.48, bigrams 0.70 vs 0.59, trigrams 0.79 vs 0.68). It is more stable, not intact.

**RQ1: is the meaning intact at T3?** Mostly, but less than SBERT suggests. 70% of canonical rewrites pass entailment in both directions (95% CI 63–77%), against 3% for unrelated pairs.

- ChatGPT 91%, PaLM 83%: faithful; mostly detail dropped when summarizing long articles.
- Pegasus(full) 57%: omits content (T3 is 67% of T0's length on average) but rarely alters it.
- Dipper 50%: alters content. Hedges become facts and details are invented; 24% of its T3 sentences are contradicted by T0.
- All of these failures happen at high SBERT, so similarity scores alone overstate preservation.

**RQ3: paraphraser fingerprints**

- The random forest reaches 0.640 accuracy at T1 [0.632, 0.649], against a 0.26 majority baseline.
- The fingerprint grows with depth: same-stage accuracy is 0.640 at T1 and 0.723 at T3.
- It is carried by word length, sentence length, punctuation and the POS mix; dependency depth contributes almost nothing.
- PaLM is hardest (recall 0.38): its features sit between ChatGPT and Dipper, and it changes the source least.
- With T0 available, adding "how much changed vs T0" features raises accuracy to 0.854 and PaLM recall to 0.74. Lexical overlap with T0 is the strongest cue.
- On unseen domains accuracy drops 1–10 points (largest for SciGen and Yelp).

## Where everything is

Start with the two write-ups. They hold every number above, with sources, examples and limitations.

| What | Path |
| --- | --- |
| RQ1 write-up (planks, meaning, 9 annotated T0/T3 examples) | `docs/final_rq1_meaning_audit.md` |
| RQ3 write-up (CIs, importance, PaLM, persistence, domains) | `docs/final_rq3_analysis.md` |
| RQ1 figures | `figures/final/style_vs_meaning_decay.png`, `figures/final/meaning_vs_iteration.png`, `figures/update3/fragility_ranking.png`, `figures/update3/skeleton_vs_skin.png` |
| RQ3 figures | `figures/final/rq3_permutation_importance.png`, `figures/final/rq3_stage_persistence.png` |
| Result tables | `data/results/final/meaning_*.csv`, `data/results/final/rq3_*.csv`, `data/results/update3/` |
| T0/T3 examples (full text + scores) | `data/results/final/meaning_examples.csv` |
| Dipper(high) raw-corpus check | `data/results/final/raw_t1_overlap.csv` |

To rerun, in the repo's Python 3.12 environment:

1. `python -m src.multimodal_audit`: skin, skeleton, style and SBERT on the full corpus (about 16 min on a GPU). Needs both Update 2 pickles from Drive.
2. `python -m src.meaning_audit`: NLI, examples, figures and dashboard files (about 20 min on a GPU). Needs only the committed dashboard sample.
3. `python -m src.fingerprint_analysis`: RQ3 follow-up (about 2 min on CPU). Needs `update2_features.pkl`, plus `update3_multimodal_scores.parquet` for the T0-relative features.
4. `python -m src.corpus_checks`: Dipper(high) check. Needs the raw CSVs in `data/raw/paraphrased_datasets/`.
5. `python -m pytest -q`: 47 tests.

## For RQ2 and the final synthesis

The strongest cross-RQ message is that the original's mark fades (RQ2) while the paraphraser's mark deepens (RQ3) and meaning mostly survives (RQ1). That gives the team an evidence-based answer to "who is the author?".

- [ ] Report RQ2 with and without Dipper(high). In the raw corpus, Dipper(high) T1 shares under 10% of its words with T0 in 16–88% of documents, depending on the dataset (all other settings 3% or less). It is content replacement, not paraphrase. It reaches chance by T3 (balanced accuracy 0.506) and makes up 1/7 of every pooled T1–T3 RQ2 score.
- [ ] Add RQ2 error analysis; the course's RQ-to-method table requires an explanation of the failure mode.
- [ ] For "did meaning survive?", cite the entailment results (70% preserved at T3), not SBERT alone. Pick 2–3 examples from the RQ1 write-up: `sci_gen-706` (hedges become facts), `eli5-16757` (a balanced answer becomes one-sided at SBERT 0.95), `xsum-752` (faithful summary).
- [ ] Use the full-corpus multimodal figure for skin vs skeleton. The style-audit figure covers only Human Yelp/XSum (3,718 chains). The style audit's structural numbers match the multimodal audit exactly, so cite its alignment validation in the Dataset section.
- [ ] Limitations to include: Dipper(high); NLI on a 294-chain sample; chatbot leftovers in some LLM-source originals ("That's correct!", "as an AI language model").

## For the dashboard

Everything the Streamlit app needs for the live T0 vs T3 comparison is committed in `data/dashboard/` (about 1 MB, no Drive download).

| File | Contents | Join |
| --- | --- | --- |
| `sample.parquet` | 294 chains × T0–T3: text, 23 features, 18 similarity metrics, chance-normalized departures | Base table, one row per `chain_id` + `stage` |
| `meaning_scores.parquet` | NLI per T1–T3 pair: added content, dropped content, contradiction, F1, preserved flag | `chain_id` + `stage` (T0 = 1 by definition) |
| `meaning_examples.parquet` | 26 curated T0/T3 pairs, tagged `meaning_kept_words_replaced`, `meaning_drift`, `typical`, `sbert_high_nli_low` | `chain_id` |
| `schema.json`, `meaning_schema.json` | Column meanings; chance-level NLI F1 = 0.16 | — |

Suggested views:

1. Pick a dataset, paraphraser and document, then show T0 and T3 side by side.
2. Show a style-drift line chart of that chain's skin, skeleton, style and meaning departures across T0–T3.
3. Show NLI verdicts for the selected pair: preserved or not, and its added and dropped shares.
4. Add a "curated examples" tab from `meaning_examples.parquet`.

The app does not exist yet and is worth 3 rubric points; it must work with more than one document.

## Team-wide

Final submission is due Dec 9, 2026 at 8:59 pm: slide deck, GitHub link inside the PDF, and the 8–10 page report.

- **Pull first.** `identity_trajectory.py` crashed on scikit-learn 1.7+ (`n_iter` was renamed to `max_iter`); this is fixed on `final`. `requirements.txt` now requires scikit-learn 1.5 or newer.
- **One library version for paper numbers.** The RQ3 random forest scores 0.640 on scikit-learn 1.9.1 versus 0.638 in Update 2, with the same data, split and seed. Logistic regression is identical. Agree on one version before final tables.
- **Data.** `update2_chains.pkl` and `update2_features.pkl` on Drive are correct. Rebuilding the chains from the raw corpus reproduces them exactly. Download `update3_multimodal_scores.parquet` (41 MB) from [Google Drive](https://drive.google.com/file/d/1quHoTBondsxEUSRRqofGa8FIp1DiuVRl/view?usp=sharing) into `data/processed/`, or rebuild it with step 1 above.
- **Report gaps vs the assignment:**
    - Background needs at least 20 papers (Update 2 has 15).
    - Add a separate Future Direction section.
    - Point the repo link to `final`, not `project-update-2`.

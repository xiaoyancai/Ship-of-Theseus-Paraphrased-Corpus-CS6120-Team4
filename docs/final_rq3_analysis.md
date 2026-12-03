# RQ3 — Paraphraser Fingerprints: Final Analysis

This extends `docs/update2_rq3_fingerprint.md`. The task, features, models and
key-disjoint `group_id` split are the same: four T1 classes, the 23 linguistic
features, seed 42, 2,416 training and 604 test groups. Four analyses are new:

- uncertainty intervals;
- which features carry the signal;
- why PaLM is the hardest class;
- whether the fingerprint persists across rewrites and domains;
- whether features describing the change from T0 help.

```bash
python -m src.fingerprint_analysis
```

All intervals are 95% percentile intervals from 2,000 bootstrap resamples of
the held-out `group_id` clusters.

> **Version note.** These runs use scikit-learn 1.9.1. The random forest scores
> 0.640 accuracy and 0.627 macro-F1, while the committed Update 2 table reports
> 0.638 and 0.623 for the same data, split and seed. Logistic regression is
> identical. The gap comes from random-forest internals changing between
> scikit-learn versions. The paper should report one version's numbers.

## 1. Held-out accuracy with uncertainty (T1)

| Model | Accuracy [95% CI] | Macro-F1 [95% CI] |
|---|---|---|
| Majority baseline | .259 [.257, .260] | .103 [.102, .103] |
| Logistic regression | .591 [.583, .599] | .578 [.569, .586] |
| Random forest | .640 [.632, .649] | .627 [.619, .636] |

The random forest's interval does not overlap logistic regression's or the
baseline's.

## 2. Which features carry the fingerprint

This uses random-forest permutation importance on the held-out test set: the drop
in macro-F1 when a feature is shuffled, over 10 repeats. Correlated features can
stand in for each other, so feature groups are also permuted jointly.

| Feature group (permuted jointly) | Macro-F1 drop |
|---|---:|
| Lexical (TTR, average word length) | .147 |
| POS proportions (16, excluding PUNCT) | .142 |
| Sentence length (mean, variance) | .137 |
| Punctuation (PUNCT share, punctuation rate) | .098 |
| Dependency depth | .010 |

The top single features are average word length (.131), mean sentence length
(.085), PUNCT share (.074), sentence-length variance (.050) and ADV share (.034).

The fingerprint sits in word choice, sentence length and punctuation. Parse depth
contributes almost nothing. This matches RQ1, where depth changes in different
directions for different paraphrasers but is not distinctive enough to identify
one. Importance describes this model on this split, not causal mechanisms.

![Permutation importance](../figures/final/rq3_permutation_importance.png)

## 3. Why PaLM is the hardest class

| Class pair | Pairs confused (test) | Mean \|SMD\| over 23 features | Largest \|SMD\| (feature) |
|---|---:|---:|---|
| ChatGPT vs PaLM | 19.4% | .157 | .74 (average word length) |
| PaLM vs Dipper | 17.2% | .152 | .51 (average word length) |
| Dipper vs Pegasus | 10.7% | .238 | .63 (PUNCT share) |
| PaLM vs Pegasus | 10.5% | .191 | .50 (PUNCT share) |
| ChatGPT vs Dipper | 8.6% | .262 | 1.32 (average word length) |
| ChatGPT vs Pegasus | 6.1% | .304 | 1.05 (average word length) |

SMD is the standardized mean difference between the two classes' training rows.
PaLM's three pairs are the three least separated on average, and the two
most-confused pairs are the two least separated overall. PaLM's T1 profile sits
between ChatGPT and Dipper, and no single feature separates PaLM from them by
more than 0.74 SD.

A plausible reason comes from the RQ1 multimodal audit. Among the four canonical
paraphrasers, PaLM changes the grammar least (T1 POS drift .091 vs .110–.117)
and has the highest BLEU (.429, Pegasus .422, ChatGPT .237, Dipper .197),
although Pegasus keeps more single words. A rewriter that keeps more of the source's style leaves a weaker style of
its own.

PaLM recall also depends on the domain: .17 on SciGen, .29 on WP, and .40–.46
elsewhere. The source label matters little (Human .36, LLM .39).

## 4. Does the fingerprint persist? (T1–T3)

These are random forests trained on one stage and tested on every stage, using
the same held-out groups.

| Trained on ↓ / tested on → | T1 | T2 | T3 |
|---|---|---|---|
| T1 | .640 [.632, .649] | .679 [.671, .687] | .703 [.695, .710] |
| T2 | .626 [.618, .635] | .689 [.681, .697] | .718 [.710, .726] |
| T3 | .607 [.598, .616] | .684 [.676, .692] | .723 [.715, .731] |

The fingerprint gets stronger with each rewrite. Same-stage accuracy rises from
.640 at T1 to .723 at T3. A model trained only on T1 identifies T3 outputs more
accurately (.703) than T1 outputs (.640). Repeated application of the same
paraphraser compounds its traits rather than washing them out.

Read this together with RQ2, where the original Human-vs-LLM signal weakens from
T0 to T3. Across the chain, the source's mark fades while the rewriter's mark
deepens.

![Stage persistence](../figures/final/rq3_stage_persistence.png)

## 5. Held-out domains (T1)

Each model is trained on the training groups of six datasets and tested on the
seventh dataset's test groups. It is compared with the in-domain forest on the
same rows.

| Held-out dataset | In-domain accuracy | Held-out accuracy [95% CI] |
|---|---:|---|
| CMV | .663 | .651 [.622, .678] |
| ELI5 | .641 | .621 [.599, .641] |
| SciGen | .629 | .533 [.510, .556] |
| TLDR | .615 | .600 [.579, .621] |
| WP | .669 | .597 [.570, .623] |
| XSum | .651 | .624 [.606, .644] |
| Yelp | .625 | .542 [.520, .564] |

The fingerprint transfers to unseen domains well above the .26 baseline.
Accuracy drops by 1–2 points on CMV and TLDR but by 8–10 points on SciGen and
Yelp, so part of what the classifier learns is domain-specific.

## 6. Adding T0-relative change features

The RQ mapping table asks for stylometric and semantic features. If the
original T0 is available, as in a forensic comparison, each rewrite can also be
described by how it changed its own original. We add 16 change features from
the multimodal audit:

- BLEU and word 1–3-gram overlap with T0;
- POS 1–3-gram and dependency-triple overlap, POS total variation and depth change;
- SBERT cosine to T0;
- the five style distances.

The split, model and test groups are unchanged
(`data/processed/update3_multimodal_scores.parquet`, from
[Google Drive](https://drive.google.com/file/d/1quHoTBondsxEUSRRqofGa8FIp1DiuVRl/view?usp=sharing) or rebuilt by `python -m src.multimodal_audit`).

| Features | T1 accuracy [95% CI] | T3 accuracy, trained on T3 |
|---|---|---|
| 23 linguistic (output only) | .640 [.632, .649] | .723 [.715, .731] |
| + 16 T0-relative change features | .854 [.848, .861] | .883 [.877, .889] |

| Class recall at T1 | Output only | + T0-relative |
|---|---:|---:|
| ChatGPT | .72 | .83 |
| PaLM | .38 | .74 |
| Dipper | .66 | .89 |
| Pegasus | .77 | .94 |

Grouped permutation importance for the combined model, as the macro-F1 drop:

| Feature group | Macro-F1 drop |
|---|---:|
| Lexical overlap with T0 | .394 |
| All 23 output features | .206 |
| Structural change vs T0 | .125 |
| Style distance to T0 | .069 |
| SBERT to T0 | .022 |

The strongest fingerprint is not how a paraphraser writes but how much of the
original it keeps. Each system has a characteristic rewriting rate. PaLM
changes the grammar least and keeps much of the wording, so it becomes
recognizable once that rate is measured: its recall rises from .38 to .74. Meaning change (SBERT) carries
little signal, because all four canonical paraphrasers mostly preserve meaning.

Unlike the output-only model, these features drift with depth: overlap with T0
keeps falling at each rewrite. A model trained at T1 drops from .854 on T1 to
.782 on T3, while a model trained at the matching stage stays at .86–.88. They
are therefore stage-specific and require access to T0.

## Limitations

- There is one key-disjoint split. Bootstrap intervals cover test-group
  sampling, not model selection or other splits.
- Permutation importance of correlated features is shared and split between them; grouped importance reduces but does not remove this.
- Per class, the leave-one-dataset-out runs use about one sixth less training data than the in-domain model.
- The four classes are the corpus's canonical settings only. Dipper(low/high)
  and Pegasus(slight) are excluded, as in Update 2.

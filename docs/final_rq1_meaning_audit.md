# RQ1 — Which Planks Go First, and Does the Meaning Survive?

This brings together the multimodal audit (`src/multimodal_audit.py`, all 132,659
chains) and the meaning audit (`src/meaning_audit.py`, NLI on the 294 dashboard
chains).

```bash
python -m src.multimodal_audit    # skin / skeleton / style / SBERT, full corpus
python -m src.meaning_audit       # NLI, examples, figures, dashboard exports
python -m src.corpus_checks       # raw-corpus Dipper(high) check
```

## 1. Answer in brief

- **Order of replacement.** Vocabulary goes first, then style, then the
  syntactic skeleton, and meaning goes last. The scale below is 0 = identical
  to T0 and 1 = as different as an unrelated document from the same dataset. At
  T3, for the four canonical paraphrasers, the family means are:
  - skin 0.71;
  - style 0.67;
  - skeleton 0.61;
  - meaning 0.20 by SBERT, or 0.36 by NLI entailment.

  The most fragile single planks are BLEU, word trigrams, sentence-length
  variance and punctuation rate. The most stable are SBERT, type–token ratio
  and POS unigrams.
- **Timing.** Most of the change happens in the first rewrite. Across the
  full-corpus metrics, 69–89% of the T0→T3 departure is already reached at T1.
- **Skeleton vs. skin.** The skeleton is more stable than the vocabulary at
  every n-gram order. Word vs. POS departure at T3 is .55 vs .48 for unigrams,
  .70 vs .59 for bigrams and .79 vs .68 for trigrams. The skeleton still changes
  by more than half of the chance level by T3, so it is more stable, not intact.
- **Meaning.** It is mostly preserved, but less than embedding similarity
  suggests, and it depends heavily on the paraphraser. At T3, 70% of
  canonical-paraphraser rewrites still pass bidirectional entailment (95% CI
  63–77%), against 3% for unrelated pairs. The rate is 91% for ChatGPT, 83% for
  PaLM, 57% for Pegasus(full) and 50% for Dipper.

![Style vs meaning decay](../figures/final/style_vs_meaning_decay.png)

## 2. Why add NLI

SBERT and BERTScore measure topical and lexical closeness, not equivalence. A
rewrite can stay on topic while dropping, adding or reversing claims. We
therefore check each sentence with an NLI model,
`cross-encoder/nli-deberta-v3-large`, in both directions:

- **T0 ⇒ Tg (`nli_fwd`):** the share of Tg sentences entailed by T0. A low value means added or altered content.
- **Tg ⇒ T0 (`nli_bwd`):** the share of T0 sentences entailed by Tg. A low value means dropped content.

A sentence counts as entailed if any 1- or 3-sentence window of the other text
entails it with p ≥ 0.5. `nli_f1` is the harmonic mean of the two directions. A
pair counts as **meaning preserved** when both directions are ≥ 0.5.

The chance level comes from 210 unrelated same-dataset T0 pairs: NLI F1 is .16
and the preserved rate is .03. Intervals come from a 1,000-resample
group-bootstrap.

**Model choice.** We first used `nli-deberta-v3-base` and dropped it. It
labelled a near-verbatim sentence as neutral whenever the premise had three
sentences. `DeBERTa-v3-large-mnli-fever-anli-ling-wanli` was also rejected,
because it labelled a stance-changing sentence as entailed. The large
cross-encoder handled both test cases correctly.

![Meaning vs iteration](../figures/final/meaning_vs_iteration.png)

## 3. Results at T3

| Setting | SBERT (full corpus) | BERTScore | T0⇒T3 | T3⇒T0 | Contradicted | NLI F1 | Preserved [95% CI] |
|---|---:|---:|---:|---:|---:|---:|---|
| ChatGPT | .878 | .863 | .94 | .75 | .02 | .81 | 91% [81, 98] |
| PaLM | .871 | .898 | .92 | .77 | .04 | .82 | 83% [71, 93] |
| Pegasus(full) | .844 | .879 | .97 | .48 | .02 | .61 | 57% [43, 71] |
| Dipper | .740 | .825 | .65 | .51 | .24 | .55 | 50% [36, 64] |
| Dipper(low) | .896 | .908 | .92 | .83 | .04 | .86 | 98% [93, 100] |
| Pegasus(slight) | .937 | .941 | .99 | .77 | .00 | .84 | 93% [86, 100] |
| Dipper(high) | .074 | .684 | .39 | .21 | .41 | .20 | 17% [7, 29] |
| *Unrelated T0 pairs* | – | – | .22 | .25 | .42 | .16 | 3% [1, 5] |

BERTScore and NLI come from the sample. Each setting has 42 chains (126 pairs
across T1–T3). "Contradicted" is the share of T3 sentences that no T0 window
entails but some T0 window contradicts. Unrelated same-topic text also scores
high on this (.42), so it is a rough signal, not a count of reversed facts.

The paraphrasers fail in different ways:

- **Pegasus(full) omits.** What it writes is supported (T0⇒T3 .97), but it
  drops content (T3⇒T0 .48). Its T3 is the shortest of the canonical four, with
  a median of 67% of T0's length. Shorter rewrites lose more T0 content
  (Spearman ρ = .51 between length ratio and T3⇒T0), while length is unrelated
  to added content (ρ = .06).
- **Dipper alters.** It is the only canonical paraphraser whose output is often
  unsupported by T0: T0⇒T3 is .65, and 24% of its T3 sentences are contradicted.
- **ChatGPT and PaLM** stay faithful. Most of what they lose on long articles is
  detail dropped when they summarize.

How well do the cheap metrics track NLI F1? The Spearman correlations are SBERT
.64, BERTScore .60, POS bigrams .60 and BLEU .58 (756 pairs, excluding
Dipper(high)). SBERT is the best proxy, but it cannot separate omission from
alteration.

## 4. Inspected T0/T3 examples

These were selected automatically per paraphraser in
`data/results/final/meaning_examples.csv`, then read in full. The full texts and
scores are in that file and in `data/dashboard/meaning_examples.parquet`.

| Chain | Scores (SBERT · T0⇒T3 · T3⇒T0) | What changed |
|---|---|---|
| `tldr-541` PaLM-source · ChatGPT | .92 · 1.00 · 1.00 | Meaning kept with new wording (BLEU .04). A one-sentence summary grows into three sentences with added evaluation ("visually appealing", "informative"). |
| `xsum-553` Human · ChatGPT | .81 · .78 · .18 | Accurate summary at 30% of the length: quotes and line-ups dropped. One domain error: rugby-league "tries" become "goals". |
| `xsum-752` Human · PaLM | .88 · .83 · .12 | Faithful summary at about 15% of the length. The low T3⇒T0 score reflects omission, not distortion. |
| `wp-593` LLAMA-source · PaLM | .92 · .87 · .59 | The story's tone is rearranged: "I start to cry" becomes "I smile… I am at peace", with the ending's resolution moved to the opening. Mostly invisible to all metrics. |
| `tldr-5424` Human · Dipper | .72 · .80 · .50 | Certainty becomes possibility: Masten "will develop" under an awarded contract becomes "a contract could be given". "AFWERX" is misspelled "Afwex". |
| `sci_gen-706` PaLM-source · Dipper | .79 · .33 · .40 | Hedges become facts: "can be more effective" becomes "has proven to be more successful", and a tool researchers "hope" to build becomes one that "has been constructed". The detail "for the last three months" is invented. |
| `eli5-16757` OpenAI-source · Pegasus(full) | .95 · 1.00 · .00 | A balanced answer becomes one-sided. "There are also arguments in favor of allowing men" is replaced by "There are arguments against", which T0 still supports. SBERT .95 and BERTScore .93 miss it; only T3⇒T0 catches the omission. |
| `tldr-425` OpenAI-source · Pegasus(full) | .27 · .67 · .00 | Degeneration: a website reference becomes a phone number repeated four times. |
| `tldr-2889` Tsinghua-source · Dipper(high) | −.07 · .00 · .00 | Total replacement: a floating dairy farm becomes "If you think we can't deal with him, you're mistaken." |

Takeaway for the "is the meaning intact?" claim: for ChatGPT, PaLM and the
light settings, the gist survives to T3 in most documents, and losses are
mostly omitted detail. For Pegasus(full) and Dipper, roughly half of rewrites
fail the bidirectional check. The failures include changed modality, fabricated
specifics and selective omission that shifts stance. All of these occur at high
SBERT, so similarity scores alone overstate preservation.

## 5. Data-quality notes

- **Dipper(high) is not paraphrase.** In the raw corpus, Dipper(high) T1 shares
  less than 10% of its word types with T0 in 16–88% of documents, depending on
  the dataset (`data/results/final/raw_t1_overlap.csv`). Every other setting is
  at most 3%. Our chains reproduce the raw CSVs exactly, so this is corpus
  content, not an alignment error. Report Dipper(high) separately as content
  replacement, and exclude it from pooled "paraphrasing" claims, including the
  pooled RQ2 T1–T3 scores.
- **Some LLM-source T0s contain chatbot artifacts**, such as "That's correct!"
  (`sci_gen-4468`) and "as an AI language model" (`tldr-425`). Rewrites often
  drop these, which lowers T3⇒T0 without any real loss of meaning.

## 6. Limitations

- NLI is run on 294 chains: 3 Human and 3 LLM per dataset × paraphraser cell.
  Per-setting intervals are wide. SBERT and the skin, skeleton and style metrics
  cover the full corpus.
- NLI is a proxy too. It misses tone and narrative changes (`wp-593`), can
  over-react on very short texts, and the 0.5 thresholds are conventions.
  Sentence windows reduce, but do not remove, errors from long premises.
- Chance normalization uses same-dataset unrelated originals. A departure above
  1 would mean "more different than a random document". Mean departures for the
  canonical paraphrasers stay below 1, but single chains can exceed it.

## 7. Dashboard handoff

- `data/dashboard/meaning_scores.parquet`: NLI scores per chain × stage (T1–T3). Join on `chain_id` + `stage` to `sample.parquet`.
- `data/dashboard/meaning_examples.parquet`: the curated T0/T3 examples with category labels and scores.
- `data/dashboard/meaning_schema.json`: column meanings and the chance-level NLI F1.

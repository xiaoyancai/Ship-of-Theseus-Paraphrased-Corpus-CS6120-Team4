# RQ2 Error Analysis

The source-attribution classifier is trained on T0 only and evaluated at T0–T3 with a group-level split. The main analysis uses all seven paraphraser variants; the sensitivity analysis repeats it after excluding Dipper(high).

## Main result

The largest macro-F1 drop occurs from T0 to T1 in both conditions. With Dipper(high), the drop is 0.140 (T0 macro F1 0.693 to T1 0.553). Without Dipper(high), the drop is 0.112 (0.693 to 0.581). Balanced accuracy remains above chance at T3 in both conditions, so the analysis supports gradual loss of source evidence rather than a definitive point of no return.

## Failure modes

- Dipper(high) produces the highest early error rates when included. Its T1 error rate is 63.7% on SciGen, 62.8% on TLDR, and 61.7% on Yelp.
- After Dipper(high) is removed, the largest remaining errors are concentrated in SciGen and TLDR, especially for ChatGPT at T2–T3.
- The classifier confuses paraphrased Human and LLM texts as their feature distributions converge, but it does not become statistically indistinguishable from chance under the saved confidence intervals.

These errors indicate that paraphrasing removes source-specific structural signals quickly, while dataset and paraphraser effects remain important sources of variation.

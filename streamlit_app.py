"""Explore the saved Ship of Theseus experiments without running model inference."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "data" / "dashboard"
RESULTS = ROOT / "data" / "results"
STAGES = ["T0", "T1", "T2", "T3"]
FAMILY_LABELS = {
    "skin": "Vocabulary",
    "skeleton": "Syntactic structure",
    "style": "Stylometry",
    "meaning": "Meaning (SBERT)",
    "meaning (NLI, sample)": "Meaning (NLI)",
}
METRIC_FAMILIES = {
    "skin": "Vocabulary",
    "skeleton": "Syntactic structure",
    "style": "Stylometry",
    "meaning": "Meaning",
}
NLI_LABELS = {
    "nli_preserved": "Passes bidirectional entailment",
    "nli_fwd": "Rewrite sentences supported by T0",
    "nli_bwd": "T0 sentences covered by the rewrite",
    "nli_contra_fwd": "Rewrite sentences contradicted by T0",
    "sbert_cosine": "SBERT cosine",
    "bertscore_f1": "BERTScore F1",
}
SETTINGS_NOTE = ("Dipper is the standard setting and Dipper(low) and Dipper(high) are its low and "
                 "high settings; Pegasus has slight and full settings.")
EXAMPLE_LABELS = {
    "meaning_kept_words_replaced": "Meaning retained despite lexical change",
    "meaning_drift": "Meaning drift",
    "typical": "Typical example",
    "sbert_high_nli_low": "High SBERT, low entailment",
}


@st.cache_data
def load_comparison():
    sample = pd.read_parquet(DASHBOARD / "sample.parquet")
    scores = pd.read_parquet(DASHBOARD / "meaning_scores.parquet")
    keys = ["chain_id", "stage"]
    comparison = sample.merge(
        scores[keys + [name for name in scores if name.startswith("nli_")]],
        on=keys, how="left", validate="one_to_one",
    )
    schema = json.loads((DASHBOARD / "schema.json").read_text())
    chance = json.loads((DASHBOARD / "meaning_schema.json").read_text())["chance_nli_f1"]
    examples = pd.read_parquet(DASHBOARD / "meaning_examples.parquet")
    return comparison, schema["metric_columns"], chance, examples


@st.cache_data
def load_result(relative_path):
    return pd.read_csv(RESULTS / relative_path)


def explore():
    comparison, metrics, chance, examples = load_comparison()
    originals = comparison.loc[comparison["stage"].eq("t0")].set_index("chain_id")

    def chain_label(chain_id):
        row = originals.loc[chain_id]
        return f"{row['key']} · {row['paraphraser']} · {row['source']}"

    mode = st.radio("Browse", ["All documents", "Curated examples"], horizontal=True)
    if mode == "Curated examples":
        category = st.selectbox("Example category", examples["category"].unique(),
                                format_func=lambda category: EXAMPLE_LABELS[category])
        options = examples.loc[examples["category"].eq(category), "chain_id"]
        chain_id = st.selectbox("Example", options, format_func=chain_label)
    else:
        filters = st.columns(3)
        dataset = filters[0].selectbox("Dataset", sorted(originals["dataset"].unique()))
        subset = originals.loc[originals["dataset"].eq(dataset)]
        paraphraser = filters[1].selectbox("Paraphraser", sorted(subset["paraphraser"].unique()))
        subset = subset.loc[subset["paraphraser"].eq(paraphraser)]
        chain_id = filters[2].selectbox("Document", subset.index, format_func=chain_label)

    chain = comparison.loc[comparison["chain_id"].eq(chain_id)].copy()
    chain = chain.set_index(chain["stage"].str.upper()).reindex(STAGES)
    row = chain.loc["T3"]
    st.caption(f"{row['dataset']} · {row['paraphraser']} · Original source: {row['source']}")
    for column, stage, title in zip(st.columns(2), ("T0", "T3"),
                                    ("T0 · Original", "T3 · Third rewrite")):
        with column:
            st.subheader(title)
            st.text_area(title, chain.at[stage, "text"], height=320,
                         key=f"{stage}-{chain_id}", disabled=True, label_visibility="collapsed")

    st.subheader("Meaning at T3")
    values = st.columns(4)
    values[0].metric("NLI preservation", "Pass" if row["nli_preserved"] == 1 else "Below threshold")
    values[1].metric("T3 sentences unsupported by T0", f"{1 - row['nli_fwd']:.0%}")
    values[2].metric("T0 sentences unsupported by T3", f"{1 - row['nli_bwd']:.0%}")
    values[3].metric("T3 sentences contradicted by T0", f"{row['nli_contra_fwd']:.0%}")
    st.caption("The preservation rule requires at least 50% sentence entailment in each direction.")

    st.subheader("Style drift across rewrites")
    drift = pd.DataFrame(index=pd.Index(STAGES, name="Stage"))
    for family, label in FAMILY_LABELS.items():
        columns = [f"norm_{name}" for name, info in metrics.items()
                   if info["family"] == family and name not in {"rougeL_f1", "bertscore_f1"}]
        if columns:
            drift[label] = chain[columns].mean(axis=1)
    drift["Meaning (NLI)"] = (1 - chain["nli_f1"].fillna({"T0": 1.0})) / (1 - chance)
    st.line_chart(drift, y_label="Normalized departure", height=340,
                  alt="How far this document's layers move from the original at each rewrite")
    st.caption("0 = original; 1 = typical departure between unrelated texts in the same dataset "
               "(NLI uses the pooled unrelated-pair baseline). Individual chains can exceed 1.")


def rq1_layers():
    st.subheader("RQ1 · Vocabulary, structure, style and meaning")
    family = load_result("final_all7/family_decay_all7.csv").set_index("family")
    family = family.rename(index=FAMILY_LABELS)[STAGES]
    st.line_chart(family.T, y_label="Normalized departure",
                  alt=f"{family['T3'].idxmax()} departs most from the original by T3 and meaning "
                      f"least; most of the change happens at the first rewrite")
    ranking = load_result("final_all7/multimodal_fragility_ranking_all7.csv")
    meaning = load_result("final/meaning_summary.csv")
    t3_pass = meaning.query("scope == 'all' and stage == 'T3' "
                            "and metric == 'nli_preserved'").iloc[0]
    unrelated = meaning.query("scope == 'random' and metric == 'nli_preserved'").iloc[0]
    st.caption(f"Full-corpus curves use {ranking['n_pairs_per_stage'].max():,} chains from all "
               "seven paraphraser settings. The NLI curve uses the full dashboard sample. At T3, "
               f"{t3_pass['mean']:.0%} passed bidirectional entailment "
               f"(95% CI {t3_pass['ci_low']:.0%}–{t3_pass['ci_high']:.0%}, "
               f"n = {t3_pass['n']}), versus {unrelated['mean']:.0%} of unrelated pairs. "
               "Dipper(high) rewrites are close to unrelated text from T1 on, which raises the "
               "pooled meaning drift.")

    st.subheader("Detailed metrics")
    departure = ["norm_departure_t1", "norm_departure_t2", "norm_departure_t3"]
    choice = st.segmented_control("Metric family", list(METRIC_FAMILIES), default="skin",
                                  required=True, format_func=lambda family: METRIC_FAMILIES[family], key="rq1_family")
    chosen = ranking.loc[ranking["family"].eq(choice)].sort_values("norm_departure_t3", ascending=False)
    curves = chosen.set_index("label")[departure].set_axis(STAGES[1:], axis=1).assign(T0=0.0)[STAGES].T
    st.line_chart(curves, y_label="Normalized departure",
                  alt=f"{METRIC_FAMILIES[choice]} metrics across rewrites; "
                      f"{chosen.iloc[0]['label']} departs most by T3")

    kinds = json.loads((DASHBOARD / "schema.json").read_text())["metric_columns"]
    table = ranking.assign(
        family_order=ranking["family"].map(list(METRIC_FAMILIES).index),
        Family=ranking["family"].map(METRIC_FAMILIES),
        Type=ranking["metric"].map(lambda name: kinds[name]["kind"].capitalize()),
        ci_t3=[f"{low:.3f}–{high:.3f}" for low, high in
               zip(ranking["norm_departure_t3_ci_low"], ranking["norm_departure_t3_ci_high"])],
    ).sort_values(["family_order", "norm_departure_t3"], ascending=[True, False])
    columns = {"Family": "Family", "label": "Metric", "Type": "Type",
               "norm_departure_t1": "T1", "norm_departure_t2": "T2", "norm_departure_t3": "T3",
               "ci_t3": "T3 95% CI", "front_load_share": "Reached by T1",
               "raw_t1": "Raw T1", "raw_t3": "Raw T3", "n_pairs_per_stage": "Pairs per stage"}
    st.dataframe(
        table[list(columns)].rename(columns=columns), hide_index=True,
        column_config={
            **{stage: st.column_config.NumberColumn(stage, format="%.2f",
                                                    help=f"Normalized departure at {stage}")
               for stage in STAGES[1:]},
            "Reached by T1": st.column_config.NumberColumn(
                format="percent", help="Share of the T3 departure already reached at T1"),
            "Raw T1": st.column_config.NumberColumn(format="%.3f"),
            "Raw T3": st.column_config.NumberColumn(format="%.3f"),
            "Pairs per stage": st.column_config.NumberColumn(format="localized"),
        },
        alt="Normalized departure of all 18 metrics at T1 to T3 for all seven paraphraser settings",
    )
    sample_pairs = ranking.loc[ranking["metric"].isin(["rougeL_f1", "bertscore_f1"]),
                               "n_pairs_per_stage"].max()
    st.caption("Normalized departure: 0 = identical to T0; 1 = as different as an unrelated text "
               "from the same domain. Raw scores are similarities (1 = identical to T0) or "
               "distances (0 = identical to T0), depending on the metric type. ROUGE-L and "
               f"BERTScore are computed on a stratified sample of {sample_pairs:,} chains per stage.")

    with st.expander("Meaning audit details (NLI sample)"):
        audit = meaning.loc[meaning["scope"].eq("all") & meaning["metric"].isin(list(NLI_LABELS))]
        audit_table = (audit.pivot(index="metric", columns="stage", values="mean")
                       .reindex(list(NLI_LABELS))
                       .join(audit.query("stage == 'T3'").set_index("metric")
                             .apply(lambda row: f"{row['ci_low']:.2f}–{row['ci_high']:.2f}", axis=1)
                             .rename("T3 95% CI"))
                       .rename(index=NLI_LABELS).rename_axis("Measure").reset_index())
        st.dataframe(audit_table, hide_index=True,
                     column_config={stage: st.column_config.NumberColumn(format="%.2f")
                                    for stage in STAGES[1:]},
                     alt="Entailment and similarity scores of the NLI audit sample at T1 to T3")
        st.caption(f"All seven settings, n = {t3_pass['n']} chains per stage (42 per paraphraser). "
                   "Values are shares of sentences or of chains, except the SBERT and BERTScore "
                   "similarities.")

        by_setting = load_result("final_all7/meaning_nli_t3_all7.csv")
        keep = by_setting["scope"].isin(["paraphraser", "all", "random"])
        setting_table = by_setting.loc[keep].assign(
            Setting=lambda frame: frame["value"].replace(
                {"all": "All 7 pooled", "unrelated T0 pairs": "Unrelated pairs"}),
            ci=lambda frame: [f"{low:.0%}–{high:.0%}" for low, high in
                              zip(frame["pass_ci_low"], frame["pass_ci_high"])])
        columns = {"Setting": "Setting", "n": "Chains", "forward": "Supported by T0",
                   "backward": "T0 covered", "contradicted": "Contradicted",
                   "pass": "Passes", "ci": "Pass 95% CI"}
        st.dataframe(
            setting_table[list(columns)].rename(columns=columns), hide_index=True,
            column_config={
                **{name: st.column_config.NumberColumn(format="%.2f")
                   for name in ["Supported by T0", "T0 covered", "Contradicted"]},
                "Passes": st.column_config.NumberColumn(format="percent"),
            },
            alt="T3 entailment for each of the seven settings, highest pass rate first",
        )
        st.caption("T3 by setting, highest pass rate first. Supported by T0: share of rewrite "
                   "sentences entailed by the original. T0 covered: share of original sentences "
                   "entailed by the rewrite.")


def rq2_attribution():
    st.subheader("RQ2 · Human versus LLM source attribution")
    sensitivity = load_result("update2/rq2_sensitivity_metrics.csv")
    conditions = {"with_dipper_high": "All variants", "without_dipper_high": "Excluding Dipper(high)"}
    source_accuracy = sensitivity.pivot(index="stage", columns="condition", values="balanced_accuracy")
    st.line_chart(source_accuracy.reindex(STAGES).rename(columns=conditions)
                  .assign(Chance=0.5), y_label="Balanced accuracy",
                  alt="Source attribution accuracy falls most at the first rewrite "
                      "but stays above chance at T3")
    with st.expander("Stage scores and 95% confidence intervals"):
        st.dataframe(sensitivity[["condition", "stage", "balanced_accuracy",
                                  "balanced_accuracy_ci_low", "balanced_accuracy_ci_high"]]
                     .replace({"condition": conditions}), hide_index=True,
                     alt="Balanced accuracy by stage with 95% confidence intervals")
    st.caption("The classifier trains on T0 with group-level splits. The largest drop is at T1 "
               "in both conditions. The pooled T3 confidence intervals remain above chance.")

    st.subheader("By paraphraser setting")
    subgroups = load_result("update2/rq2_subgroup_metrics.csv")
    by_setting = subgroups.loc[subgroups["dimension"].eq("paraphraser")
                               & subgroups["stage"].isin(STAGES[1:])]
    settings = by_setting.pivot(index="stage", columns="value", values="balanced_accuracy")
    settings = settings.reindex(STAGES[1:])[settings.loc["T3"].sort_values(ascending=False).index]
    best, worst = settings.columns[0], settings.columns[-1]
    st.line_chart(settings.assign(Chance=0.5), y_label="Balanced accuracy",
                  alt=f"Attribution holds best on {best} rewrites and falls to near chance "
                      f"on {worst}")
    st.caption(f"The same T0-trained classifier, scored separately on each setting's rewrites. "
               f"At T3, balanced accuracy ranges from {settings.at['T3', worst]:.0%} for {worst} "
               f"to {settings.at['T3', best]:.0%} for {best}. Lighter rewrites leave more of the "
               f"source signal. {SETTINGS_NOTE}")
    with st.expander("Per-setting scores"):
        setting_table = (by_setting.assign(order=by_setting["value"].map(list(settings.columns).index))
                         .sort_values(["order", "stage"])
                         [["value", "stage", "n", "balanced_accuracy", "recall_human", "recall_llm"]]
                         .rename(columns={"value": "Setting", "stage": "Stage", "n": "Texts",
                                          "balanced_accuracy": "Balanced accuracy",
                                          "recall_human": "Human recall", "recall_llm": "LLM recall"}))
        st.dataframe(setting_table, hide_index=True,
                     column_config={name: st.column_config.NumberColumn(format="%.3f")
                                    for name in ["Balanced accuracy", "Human recall", "LLM recall"]},
                     alt="Balanced accuracy and class recall for each paraphraser setting at T1 to T3")


def rq3_fingerprints():
    st.subheader("RQ3 · Paraphraser fingerprints")
    transfer = load_result("final_all7/rq3_stage_transfer.csv")
    same_stage = transfer.loc[transfer["train_stage"].eq(transfer["test_stage"])]
    majority = load_result("final_all7/rq3_t1_bootstrap.csv").set_index("model").at[
        "majority_baseline", "accuracy"]
    st.line_chart(same_stage.pivot(index="test_stage", columns="features", values="accuracy")
                  .reindex(STAGES[1:]), y_label="Accuracy",
                  alt="Paraphraser identification gets easier with each rewrite, "
                      "and T0-relative features help most")
    counts = load_result("final_all7/rq3_confusion_matrices.csv").query("model == 'random_forest'")
    same_family = (counts["true_label"].str.split("(").str[0]
                   == counts["predicted_label"].str.split("(").str[0])
    family_accuracy = counts.loc[same_family, "count"].sum() / counts["count"].sum()
    st.caption(f"Seven-way, same-stage classification on the same held-out documents. The "
               f"T0-relative condition assumes access to the original text. The majority baseline "
               f"is about {majority:.0%}. Settings of one paraphraser are hard to tell apart: "
               f"counting a prediction of the right paraphraser at another setting as correct "
               f"raises T1 accuracy to {family_accuracy:.0%}.")
    with st.expander("Same-stage scores and 95% confidence intervals"):
        st.dataframe(same_stage[["features", "test_stage", "accuracy",
                                 "accuracy_ci_low", "accuracy_ci_high"]], hide_index=True,
                     alt="Same-stage accuracy with 95% confidence intervals")


def identity_trajectory():
    st.subheader("Identity trajectory: how close do human- and LLM-sourced texts get?")
    st.image(str(ROOT / "figures" / "final" / "rq2_identity_gap.png"), width="stretch",
             alt="One rewrite removes about half of the style difference between human- and "
                 "LLM-sourced texts; T2 and T3 change it little, and it never reaches zero.")
    st.caption("Left: the share of the T0 style gap left at each stage. The gap is the distance "
               "between the average human-sourced and average LLM-sourced text in the PCA "
               "projection of 23 style features. Right: where each group's average text sits; "
               "dashed lines show the gap. The RQ2 classifier agrees: its edge over 50% chance "
               "falls to 57% of its T0 value at T1 and 44% at T3.")
    with st.expander("Individual texts (t-SNE)"):
        st.image(str(ROOT / "figures" / "update2" / "rq2_tsne_identity_trajectory.png"),
                 width="stretch",
                 alt="Individual human- and LLM-sourced texts overlap heavily at every stage.")
        st.caption("2,800 sampled texts. Individual texts overlap heavily at every stage, "
                   "so the gap above is a difference between group averages.")
    downloads = [("update2", "rq2_pca_embeddings.csv", "PCA coordinates"),
                 ("update2", "rq2_tsne_embeddings.csv", "t-SNE coordinates"),
                 ("update2", "rq2_identity_separation.csv", "Centroid distances"),
                 ("final", "rq2_identity_gap.csv", "Difference left by stage")]
    with st.expander("Data behind these charts", icon=":material/download:"):
        for column, (folder, file, label) in zip(st.columns(len(downloads)), downloads):
            column.download_button(label, (RESULTS / folder / file).read_bytes(), file, "text/csv")


def main():
    st.set_page_config(page_title="Ship of Theseus · Authorial Identity", layout="wide")
    st.title("Tracing authorial identity through iterative paraphrasing")
    explore_tab, rq1_tab, rq2_tab, rq3_tab, conclusion_tab = st.tabs(
        ["Compare documents", "RQ1 · Layer drift", "RQ2 · Source attribution",
         "RQ3 · Paraphraser fingerprints", "Conclusion"])
    with explore_tab:
        explore()
    with rq1_tab:
        rq1_layers()
    with rq2_tab:
        rq2_attribution()
        identity_trajectory()
    with rq3_tab:
        rq3_fingerprints()
    with conclusion_tab:
        st.markdown("""
Repeated paraphrasing changes different parts of a text's identity at different rates.
Across all seven paraphraser settings, stylometry and vocabulary drift most by T3, syntactic
structure less, and meaning least. Bidirectional entailment passes for 70% of the 294 T3 pairs
audited (95% CI 65–75%), against 3% of unrelated pairs, ranging from 98% for Dipper(low) to
17% for Dipper(high). High embedding similarity can coexist with omitted or contradicted claims.

The original source category becomes harder to recover. Balanced accuracy for the classifier
trained on T0 falls from 80.0% at T0 to 63.1% at T3 across all variants, and to 65.2%
when Dipper(high) is excluded. Meanwhile, seven-way same-stage identification of the
paraphraser setting using linguistic features rises from 48.5% at T1 to 55.6% at T3. Together,
these results
show that broad meaning often survives even as evidence of the original source weakens
and traces of the rewriting system become more detectable.

These experiments measure Human-versus-LLM source categories and paraphraser fingerprints.
They cannot establish individual author identity or an iteration at which identity disappears.
The entailment audit covers a sample, and Dipper(high) sometimes replaces content outright,
so the attribution comparison includes a sensitivity analysis.
""")


if __name__ == "__main__":
    main()

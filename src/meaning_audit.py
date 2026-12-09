"""RQ1 meaning audit: sentence-level NLI on the dashboard chains, semantic summaries, and T0/T3 examples.

Run: python -m src.meaning_audit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
import pandas as pd

from src.multimodal_audit import (
    CANONICAL, FAMILIES, FAMILY_COLORS, FAMILY_MARKERS, GRID, INK, INK_SECONDARY,
    METRICS, SAMPLE_ONLY, cluster_bootstrap_ratio, resolve_device,
)

ROOT = Path(__file__).resolve().parent.parent
NLI_MODEL = "cross-encoder/nli-deberta-v3-large"
STAGES = ["t1", "t2", "t3"]
PAIR_COLS = ["chain_id", "chain_idx", "dataset", "key", "source", "source_group", "paraphraser", "group_id", "stage"]
CARRY = ["bleu", "word_2gram_f1", "pos_2gram_f1", "sbert_cosine", "bertscore_f1"]
NLI_COLS = ["nli_fwd", "nli_bwd", "nli_contra_fwd", "nli_f1", "nli_preserved"]
SUMMARY_METRICS = ["sbert_cosine", "bertscore_f1", "bleu"] + NLI_COLS
# Paraphraser -> (family color slot, line style).
STYLE = {
    "ChatGPT": ("skin", "-"), "PaLM": ("skeleton", "-"),
    "Dipper": ("meaning", "-"), "Dipper(low)": ("meaning", "--"), "Dipper(high)": ("meaning", ":"),
    "Pegasus(full)": ("style", "-"), "Pegasus(slight)": ("style", "--"),
}

_SENTENCIZER = None


def split_sentences(text: str, max_words: int = 60) -> list[str]:
    global _SENTENCIZER
    if _SENTENCIZER is None:
        import spacy

        _SENTENCIZER = spacy.blank("en")
        _SENTENCIZER.add_pipe("sentencizer")
    pieces = []
    for sent in _SENTENCIZER(str(text)).sents:
        words = sent.text.split()
        pieces += [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    pieces = [p for p in pieces if any(ch.isalnum() for ch in p)]
    return pieces or [str(text).strip()]


def windows(sentences: list[str], sizes: tuple[int, ...] = (1, 3)) -> list[str]:
    out = []
    for size in sizes:
        out += [" ".join(sentences[i:i + size]) for i in range(max(1, len(sentences) - size + 1))]
    return list(dict.fromkeys(out))


def aggregate(probs: np.ndarray) -> dict[str, float]:
    """probs: (hypothesis sentences, premise windows, [contradiction, entailment, neutral])."""
    entail = probs[..., 1].max(axis=1) >= 0.5
    contra = ~entail & (probs[..., 0].max(axis=1) >= 0.5)
    zs = (probs[..., 1] - probs[..., 0]).max(axis=1)
    return {"entail": float(entail.mean()), "contra": float(contra.mean()), "zs": float(zs.mean())}


def nli_scores(premises, hypotheses, predict, sizes: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    """SummaC-style: each hypothesis sentence is judged against every 1- and 3-sentence premise window."""
    plans, needed = [], {}
    for premise, hypothesis in zip(premises, hypotheses):
        chunks, hyps = windows(split_sentences(premise), sizes), split_sentences(hypothesis)
        plans.append((chunks, hyps))
        for h in hyps:
            for c in chunks:
                needed.setdefault((c, h), len(needed))
    probs = predict(list(needed)) if needed else np.zeros((0, 3))
    rows = [aggregate(probs[np.array([[needed[(c, h)] for c in chunks] for h in hyps])])
            for chunks, hyps in plans]
    return pd.DataFrame(rows)


def load_nli(model_name: str, device: str, batch_size: int):
    from sentence_transformers import CrossEncoder

    import torch

    kwargs = {"dtype": torch.bfloat16} if device == "cuda" else {}
    model = CrossEncoder(model_name, device=device, model_kwargs=kwargs)
    id2label = model.model.config.id2label if model.model is not None else None
    if not id2label:
        raise ValueError(f"{model_name} does not define its NLI labels (config.id2label)")
    index = {v.lower(): k for k, v in id2label.items()}
    order = [index["contradiction"], index["entailment"], index["neutral"]]

    def predict(pairs):
        lengths = np.array([len(a) + len(b) for a, b in pairs])
        sort = np.argsort(lengths)  # less padding
        probs = model.predict([pairs[i] for i in sort], batch_size=batch_size, apply_softmax=True,
                              convert_to_numpy=True, show_progress_bar=True)
        out = np.empty_like(probs, dtype=np.float32)
        out[sort] = probs
        return out[:, order]

    return predict


def build_pairs(sample: pd.DataFrame) -> pd.DataFrame:
    t0 = sample.loc[sample["stage"].eq("t0"), ["chain_id", "text"]].rename(columns={"text": "t0_text"})
    pairs = sample.loc[sample["stage"].isin(STAGES), PAIR_COLS + ["text"] + CARRY]
    return pairs.merge(t0, on="chain_id", how="left", validate="many_to_one").reset_index(drop=True)


def random_origin_pairs(sample: pd.DataFrame, per_dataset: int = 30, seed: int = 42) -> pd.DataFrame:
    """Unrelated T0 pairs (different group_id) within each dataset: the chance level."""
    t0 = sample[sample["stage"].eq("t0")].drop_duplicates(["dataset", "key", "source"])
    rng = np.random.default_rng(seed)
    rows = []
    for dataset, part in t0.groupby("dataset", sort=True):
        part = part.reset_index(drop=True)
        a, b = rng.integers(0, len(part), per_dataset * 4), rng.integers(0, len(part), per_dataset * 4)
        keep = part["group_id"].to_numpy()[a] != part["group_id"].to_numpy()[b]
        for i, j in list(zip(a[keep], b[keep]))[:per_dataset]:
            rows.append({"dataset": dataset, "group_id": part.at[i, "group_id"], "paraphraser": "random",
                         "source_group": part.at[i, "source_group"], "stage": "random",
                         "t0_text": part.at[i, "text"], "text": part.at[j, "text"]})
    return pd.DataFrame(rows)


def score_pairs(pairs: pd.DataFrame, predict, sizes: tuple[int, ...] = (1, 3)) -> pd.DataFrame:
    n = len(pairs)
    both = nli_scores(list(pairs["t0_text"]) + list(pairs["text"]),
                      list(pairs["text"]) + list(pairs["t0_text"]), predict, sizes)
    fwd, bwd = both.iloc[:n].reset_index(drop=True), both.iloc[n:].reset_index(drop=True)
    out = pairs.reset_index(drop=True).copy()
    out["nli_fwd"] = fwd["entail"]  # Tg sentences supported by T0 (no added content)
    out["nli_bwd"] = bwd["entail"]  # T0 sentences supported by Tg (no omitted content)
    out["nli_contra_fwd"] = fwd["contra"]  # not entailed by any window, contradicted by one
    out["nli_zs_fwd"], out["nli_zs_bwd"] = fwd["zs"], bwd["zs"]
    total = out["nli_fwd"] + out["nli_bwd"]
    out["nli_f1"] = np.where(total > 0, 2 * out["nli_fwd"] * out["nli_bwd"] / total.where(total > 0, 1), 0.0)
    out["nli_preserved"] = ((out["nli_fwd"] >= 0.5) & (out["nli_bwd"] >= 0.5)).astype(float)
    return out


def by_value_and_stage(frame: pd.DataFrame, column: str) -> list[tuple[str, str, pd.DataFrame]]:
    """(value, stage, rows) for each group; a two-column groupby key is a (value, stage) pair."""
    return [(*cast("tuple[str, str]", key), group) for key, group in frame.groupby([column, "stage"])]


def summarize(scored: pd.DataFrame, random: pd.DataFrame, samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    parts = [("all", "all", s, g) for s, g in scored.groupby("stage")]
    parts += [("canonical", "4 canonical", s, g)
              for s, g in scored[scored["paraphraser"].isin(CANONICAL)].groupby("stage")]
    parts += [("paraphraser", v, s, g) for v, s, g in by_value_and_stage(scored, "paraphraser")]
    parts += [("source_group", v, s, g) for v, s, g in by_value_and_stage(scored, "source_group")]
    parts += [("random", "unrelated T0 pairs", "random", random)]
    rows = []
    for number, (scope, value, stage, part) in enumerate(parts):
        for metric in SUMMARY_METRICS:
            if metric not in part or part[metric].isna().all():
                continue
            point, low, high = cluster_bootstrap_ratio(
                part[metric].to_numpy(dtype=float), np.ones(len(part)), part["group_id"].to_numpy(),
                samples=samples, random_state=seed + number)
            rows.append({"scope": scope, "value": value, "stage": str(stage).upper(), "metric": metric,
                         "n": int(part[metric].notna().sum()), "n_groups": int(part["group_id"].nunique()),
                         "mean": point, "ci_low": low, "ci_high": high})
    return pd.DataFrame(rows)


def metric_agreement(scored: pd.DataFrame) -> pd.DataFrame:
    """Spearman rho between NLI F1 and the other similarity metrics."""
    rows = []
    for name, part in [("all 7 settings", scored), ("without Dipper(high)", scored[scored["paraphraser"].ne("Dipper(high)")])]:
        for metric in ["sbert_cosine", "bertscore_f1", "bleu", "word_2gram_f1", "pos_2gram_f1"]:
            rho = part["nli_f1"].corr(part[metric], method="spearman")
            rows.append({"subset": name, "metric": metric, "spearman_rho_with_nli_f1": rho, "n": len(part)})
    return pd.DataFrame(rows)


def pick_examples(scored: pd.DataFrame, stage: str = "t3") -> pd.DataFrame:
    """Per paraphraser: meaning kept with new words, meaning drift, typical, SBERT-high/NLI-low."""
    rows = []
    for paraphraser, part in scored[scored["stage"].eq(stage)].groupby("paraphraser", sort=True):
        median = part["sbert_cosine"].median()
        picks = [
            ("meaning_kept_words_replaced",
             part[part["bleu"] <= part["bleu"].median()].sort_values(["nli_f1", "sbert_cosine"], ascending=False)),
            ("meaning_drift", part.sort_values(["nli_f1", "sbert_cosine"])),
            ("typical", part.assign(_d=(part["sbert_cosine"] - median).abs()).sort_values("_d")),
            ("sbert_high_nli_low", part[(part["sbert_cosine"] >= median) & (part["nli_f1"] < 0.5)].sort_values("nli_f1")),
        ]
        seen = set()
        for category, ranked in picks:
            ranked = ranked[~ranked.index.isin(seen)]
            if ranked.empty:
                continue
            seen.add(ranked.index[0])
            rows.append({"category": category, **part.loc[ranked.index[0]].drop(labels="_d", errors="ignore").to_dict()})
    examples = pd.DataFrame(rows).rename(columns={"text": "tg_text"})
    front = ["category", "chain_id", "dataset", "source", "paraphraser", "stage"]
    return examples[front + [c for c in examples.columns if c not in front]]


def _style(ax) -> None:
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK)


def plot_meaning(corpus: pd.DataFrame, summary: pd.DataFrame, output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sbert = corpus[(corpus["scope"].eq("paraphraser")) & corpus["metric"].eq("sbert_cosine")]
    bert = corpus[(corpus["scope"].eq("paraphraser")) & corpus["metric"].eq("bertscore_f1")]
    nli = summary[summary["scope"].eq("paraphraser") & summary["metric"].eq("nli_f1")]
    chance = summary[summary["scope"].eq("random") & summary["metric"].eq("nli_f1")]["mean"]
    panels = [
        (sbert, "raw_mean", "SBERT cosine to T0", f"all {int(sbert.loc[sbert['stage'].eq('T1'), 'n'].sum()):,} chains"),
        (bert, "raw_mean", "BERTScore F1 to T0", "stratified sample"),
        (nli, "mean", "NLI bidirectional entailment (F1)", "dashboard sample"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    for ax, (data, column, title, note) in zip(axes, panels):
        for paraphraser, (family, linestyle) in STYLE.items():
            series = data[data["value"].eq(paraphraser)].set_index("stage")[column]
            if series.empty:
                continue
            y = [1.0] + [series.get(s.upper(), np.nan) for s in STAGES]
            ax.plot(range(4), y, color=FAMILY_COLORS[family], linestyle=linestyle, linewidth=2,
                    marker=FAMILY_MARKERS[family], markersize=6, label=paraphraser)
        ax.set_xticks(range(4), ["T0", "T1", "T2", "T3"])
        ax.set_title(f"{title}\n({note})", loc="left", color=INK, fontsize=10)
        _style(ax)
    if len(chance):
        axes[2].axhline(float(chance.iloc[0]), color=INK_SECONDARY, linestyle=":", linewidth=1)
        axes[2].text(0.1, float(chance.iloc[0]) - 0.02, f"unrelated T0 pairs ({float(chance.iloc[0]):.2f})",
                     va="top", fontsize=8, color=INK_SECONDARY)
        axes[2].set_ylim(0, 1.05)
    axes[0].set_ylabel("Similarity to the original (T0 = 1)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("RQ1: Is the meaning still there? Semantic similarity to T0 across rewrites",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


SCOPE_NAMES = {"canonical": "4 canonical paraphrasers", "all": "all 7 paraphraser settings"}


def nli_departure(summary: pd.DataFrame, scope: str = "canonical") -> pd.Series:
    """NLI F1 for a pooled scope (canonical or all) on the chance-normalized scale: (1 - F1) / (1 - chance F1).

    Unlike the full-corpus metrics, which use a separate unrelated-text baseline per domain, the chance F1
    here is one pooled mean over all unrelated pairs (30 per domain, 210 in total), as the paper states.
    """
    f1 = summary[summary["metric"].eq("nli_f1")]
    chance = float(f1.loc[f1["scope"].eq("random"), "mean"].iloc[0])
    stage = f1[f1["scope"].eq(scope)].set_index("stage")["mean"]
    return pd.Series({"T0": 0.0, **{s: (1 - stage[s]) / (1 - chance) for s in ["T1", "T2", "T3"]}})


def plot_family_decay(corpus: pd.DataFrame, output: Path, nli: pd.Series | None = None,
                      scope: str = "canonical") -> pd.DataFrame:
    """Chance-normalized departure per family for a pooled scope (canonical or all), full-corpus metrics only."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = corpus[corpus["scope"].eq(scope) & corpus["stage"].isin(["T1", "T2", "T3"])
                  & ~corpus["metric"].isin(SAMPLE_ONLY)]
    wide = data.pivot(index="metric", columns="stage", values="normalized_departure")[["T1", "T2", "T3"]]
    wide.insert(0, "T0", 0.0)
    wide["family"] = [METRICS[m][0] for m in wide.index]
    family_mean = wide.groupby("family")[["T0", "T1", "T2", "T3"]].mean().reindex(FAMILIES)
    names = {"skin": "Skin: vocabulary", "skeleton": "Skeleton: POS/dependency", "style": "Style: stylometry",
             "meaning": "Meaning: SBERT"}
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    for metric, row in wide.iterrows():
        ax.plot(range(4), row[["T0", "T1", "T2", "T3"]].to_numpy(float), color=FAMILY_COLORS[row.family],
                linewidth=1, alpha=0.35)
    end_labels = []
    for family, row in family_mean.iterrows():
        n = int((wide["family"] == family).sum())
        ax.plot(range(4), row.to_numpy(float), color=FAMILY_COLORS[family], linewidth=2.6,
                marker=FAMILY_MARKERS[family], markersize=8,
                label=names[family] + (f" (mean of {n} metrics)" if n > 1 else ""))
        end_labels.append(float(row["T3"]))
    if nli is not None:
        ax.plot(range(4), nli.to_numpy(float), color=FAMILY_COLORS["meaning"], linewidth=2.2, linestyle="--",
                marker="D", markerfacecolor="white", markersize=7, label="Meaning: NLI entailment (dashboard sample)")
        end_labels.append(float(nli["T3"]))
    placed = []  # keep T3 value labels at least 0.03 apart so near-ties stay readable
    for value in sorted(end_labels):
        placed.append(max(value, placed[-1] + 0.03) if placed else value)
    for value, y in zip(sorted(end_labels), placed):
        ax.text(3.08, y, f"{value:.2f}", va="center", fontsize=9, color=INK)
    ax.axhline(1.0, color=INK_SECONDARY, linestyle=":", linewidth=1)
    ax.text(3.0, 1.015, "unrelated same-domain text", fontsize=8, color=INK_SECONDARY, va="bottom", ha="right")
    ax.set_xticks(range(4), ["T0", "T1", "T2", "T3"])
    ax.set_xlim(-0.1, 3.35)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Departure from T0 (0 = identical, 1 = unrelated)")
    ax.set_title(f"Style and surface decay vs. meaning decay\n({SCOPE_NAMES[scope]}, all 7 datasets; thin lines = single metrics)",
                 loc="left", color=INK, fontsize=11)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    table = family_mean.rename_axis("family").reset_index()
    if nli is not None:
        table = pd.concat([table, pd.DataFrame([{"family": "meaning (NLI, sample)", **nli.to_dict()}])], ignore_index=True)
    return table


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample", type=Path, default=ROOT / "data/dashboard/sample.parquet")
    parser.add_argument("--corpus-summary", type=Path, default=ROOT / "data/results/update3/multimodal_summary.csv")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "data/results/final")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures/final")
    parser.add_argument("--dashboard-dir", type=Path, default=ROOT / "data/dashboard")
    parser.add_argument("--model", default=NLI_MODEL)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--window-sizes", type=int, nargs="+", default=[1, 3])
    parser.add_argument("--random-per-dataset", type=int, default=30)
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    sample = pd.read_parquet(args.sample)
    corpus = pd.read_csv(args.corpus_summary)
    pairs, random = build_pairs(sample), random_origin_pairs(sample, args.random_per_dataset, args.seed)
    device = resolve_device(args.device)
    print(f"{len(pairs):,} chain pairs + {len(random):,} unrelated pairs on {device}", flush=True)
    predict = load_nli(args.model, device, args.batch_size)
    scored = score_pairs(pd.concat([pairs, random], ignore_index=True), predict, tuple(args.window_sizes))
    random_scored = scored[scored["stage"].eq("random")]
    scored = scored[scored["stage"].ne("random")].reset_index(drop=True)

    summary = summarize(scored, random_scored, args.bootstrap_samples, args.seed)
    agreement = metric_agreement(scored)
    examples = pick_examples(scored)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    nli_out = ["chain_id", "chain_idx", "stage", "nli_fwd", "nli_bwd", "nli_contra_fwd", "nli_zs_fwd", "nli_zs_bwd",
               "nli_f1", "nli_preserved"]
    scored[PAIR_COLS + CARRY + nli_out[2:]].to_csv(args.results_dir / "meaning_pair_scores.csv", index=False)
    random_scored.drop(columns=["t0_text", "text"]).to_csv(args.results_dir / "meaning_random_pairs.csv", index=False)
    summary.to_csv(args.results_dir / "meaning_summary.csv", index=False)
    agreement.to_csv(args.results_dir / "meaning_metric_agreement.csv", index=False)
    examples.to_csv(args.results_dir / "meaning_examples.csv", index=False)
    family = plot_family_decay(corpus, args.figures_dir / "style_vs_meaning_decay.png", nli_departure(summary))
    family.to_csv(args.results_dir / "family_decay_canonical.csv", index=False)
    plot_meaning(corpus, summary, args.figures_dir / "meaning_vs_iteration.png")

    args.dashboard_dir.mkdir(parents=True, exist_ok=True)
    scored[nli_out].to_parquet(args.dashboard_dir / "meaning_scores.parquet", index=False)
    examples.to_parquet(args.dashboard_dir / "meaning_examples.parquet", index=False)
    schema = {
        "meaning_scores.parquet": {
            "join": "chain_id + stage onto sample.parquet (t1-t3; T0 is 1 by definition)",
            "nli_fwd": "share of Tg sentences entailed by T0 (low = added content)",
            "nli_bwd": "share of T0 sentences entailed by Tg (low = dropped content)",
            "nli_contra_fwd": "share of Tg sentences not entailed and contradicted by some T0 window",
            "nli_zs_fwd / nli_zs_bwd": "mean best (P(entail) - P(contradiction)), -1..1",
            "nli_f1": "harmonic mean of nli_fwd and nli_bwd",
            "nli_preserved": "1 if nli_fwd >= 0.5 and nli_bwd >= 0.5",
        },
        "meaning_examples.parquet": {
            "category": "meaning_kept_words_replaced | meaning_drift | typical | sbert_high_nli_low",
            "t0_text / tg_text": "original and rewrite (stage column, T3)",
        },
        "nli_model": args.model,
        "method": f"sentence-level NLI; a hypothesis sentence counts as entailed if any {args.window_sizes}-sentence premise window entails it (p >= 0.5)",
        "chance_nli_f1": float(summary.loc[summary["scope"].eq("random") & summary["metric"].eq("nli_f1"), "mean"].iloc[0]),
    }
    (args.dashboard_dir / "meaning_schema.json").write_text(json.dumps(schema, indent=2) + "\n")

    view = summary[summary["scope"].eq("paraphraser") & summary["metric"].isin(["sbert_cosine", "nli_f1", "nli_preserved"])]
    print(view.pivot_table(index=["value", "stage"], columns="metric", values="mean").round(3).to_string())
    print(agreement.round(3).to_string(index=False))
    print(f"{len(examples)} examples -> {args.results_dir / 'meaning_examples.csv'}")


if __name__ == "__main__":
    main()

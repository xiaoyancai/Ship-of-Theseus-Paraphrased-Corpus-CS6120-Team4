"""RQ1 pooled over all 7 paraphraser settings, rebuilt from the saved score summaries (no rescoring).

The multimodal audit and the NLI audit already score every setting, and their summaries keep an
"all" scope (132,659 chains; 294 NLI chains) next to the "canonical" one. This writes the RQ1 headline
outputs for the all-7 pool beside the canonical numbers, so the two can be compared directly.

Run: python -m src.rq1_all_settings
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.meaning_audit import nli_departure, plot_family_decay
from src.multimodal_audit import fragility_table, plot_fragility, plot_skeleton_vs_skin

ROOT = Path(__file__).resolve().parent.parent
POOLS = {"canonical": "4 canonical", "all": "all"}
NGRAMS = [(n, f"word_{n}gram_f1", f"pos_{n}gram_f1") for n in (1, 2, 3)]
NLI_TABLE = {"nli_fwd": "forward", "nli_bwd": "backward", "nli_preserved": "pass", "nli_contra_fwd": "contradicted"}


def ngram_gap(corpus: pd.DataFrame, stage: str = "T3") -> pd.DataFrame:
    """Word vs POS n-gram departure (skin vs skeleton) for each pool and each setting."""
    part = corpus[corpus["stage"].eq(stage) & corpus["scope"].isin(["canonical", "all", "paraphraser"])]
    wide = part.pivot_table(index=["scope", "value"], columns="metric", values="normalized_departure")
    rows = []
    for (scope, value), row in wide.iterrows():
        for n, word, pos in NGRAMS:
            rows.append({"scope": scope, "value": value, "stage": stage, "order": n, "word": row[word],
                         "pos": row[pos], "dep_triple": row["dep_triple_f1"], "gap": row[word] - row[pos]})
    return pd.DataFrame(rows)


def nli_table(summary: pd.DataFrame, stage: str = "T3") -> pd.DataFrame:
    """T3 bidirectional entailment per setting, per pool and for unrelated pairs (the paper's Table 3)."""
    keep = summary[summary["metric"].isin(NLI_TABLE)
                   & (summary["stage"].eq(stage) | summary["scope"].eq("random"))
                   & summary["scope"].isin(["canonical", "all", "paraphraser", "random"])]
    table = keep.pivot_table(index=["scope", "value"], columns="metric", values="mean").rename(columns=NLI_TABLE)
    ci = keep[keep["metric"].eq("nli_preserved")].set_index(["scope", "value"])[["ci_low", "ci_high", "n"]]
    table = table.join(ci.rename(columns={"ci_low": "pass_ci_low", "ci_high": "pass_ci_high"}))
    order = {"paraphraser": 0, "canonical": 1, "all": 2, "random": 3}
    table = table.reset_index().sort_values(["scope", "pass"], key=lambda s: s.map(order) if s.name == "scope"
                                            else -s, kind="stable")
    return table[["scope", "value", "n", *NLI_TABLE.values(), "pass_ci_low", "pass_ci_high"]].reset_index(drop=True)


def headline(corpus: pd.DataFrame, summary: pd.DataFrame, families: dict[str, pd.DataFrame],
             gaps: pd.DataFrame, nli: pd.DataFrame) -> dict:
    out = {}
    for pool, value in POOLS.items():
        fam = families[pool].set_index("family")
        rank = fragility_table(corpus, pool)
        gap = gaps[gaps["scope"].eq(pool)].set_index("order")
        row = nli[nli["scope"].eq(pool)].iloc[0]
        n = int(corpus.loc[corpus["scope"].eq(pool) & corpus["stage"].eq("T1"), "n"].max())
        out[pool] = {
            "n_chains": n,
            "family_departure": {f: {s: round(float(fam.loc[f, s]), 3) for s in ["T1", "T2", "T3"]}
                                 for f in ["skin", "skeleton", "style", "meaning", "meaning (NLI, sample)"]},
            "t3_word_vs_pos": {f"{n}-gram": [round(float(gap.loc[n, "word"]), 3), round(float(gap.loc[n, "pos"]), 3)]
                               for n in (1, 2, 3)},
            "most_fragile_t1": rank.loc[~rank["sample_only"], "label"].head(3).tolist(),
            "nli_t3_pass": round(float(row["pass"]), 3),
            "nli_t3_pass_ci": [round(float(row["pass_ci_low"]), 3), round(float(row["pass_ci_high"]), 3)],
            "nli_t3_n": int(row["n"]),
        }
    out["unrelated_nli_pass"] = round(float(nli.loc[nli["scope"].eq("random"), "pass"].iloc[0]), 3)
    return out


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus-summary", type=Path, default=ROOT / "data/results/update3/multimodal_summary.csv")
    parser.add_argument("--meaning-summary", type=Path, default=ROOT / "data/results/final/meaning_summary.csv")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "data/results/final_all7")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "figures/final_all7")
    args = parser.parse_args(argv)

    corpus, summary = pd.read_csv(args.corpus_summary), pd.read_csv(args.meaning_summary)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)

    families = {}
    for pool in POOLS:  # canonical recomputed here only for the side-by-side comparison
        out = args.figures_dir / "style_vs_meaning_decay.png" if pool == "all" else args.results_dir / "_unused.png"
        families[pool] = plot_family_decay(corpus, out, nli_departure(summary, pool), scope=pool)
    (args.results_dir / "_unused.png").unlink(missing_ok=True)
    families["all"].to_csv(args.results_dir / "family_decay_all7.csv", index=False)

    ranking = fragility_table(corpus, "all")
    ranking.to_csv(args.results_dir / "multimodal_fragility_ranking_all7.csv", index=False)
    plot_fragility(ranking, args.figures_dir / "fragility_ranking_all7.png",
                   "All 7 paraphraser settings (includes Dipper(high), whose rewrites are largely unrelated to T0)")
    plot_skeleton_vs_skin(corpus, args.figures_dir / "skeleton_vs_skin.png", pooled="all")

    gaps = ngram_gap(corpus)
    gaps.to_csv(args.results_dir / "rq1_word_vs_pos_t3.csv", index=False)
    nli = nli_table(summary)
    nli.to_csv(args.results_dir / "meaning_nli_t3_all7.csv", index=False)

    result = headline(corpus, summary, families, gaps, nli)
    (args.results_dir / "rq1_all7_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    print(nli.round(3).to_string(index=False))
    return result


if __name__ == "__main__":
    main()

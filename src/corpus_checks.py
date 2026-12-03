"""Raw-corpus check: how often a first rewrite (T1) shares almost no vocabulary with its original.

Needs the raw CSVs (github.com/tripto03/Ship_of_theseus_paraphrased_copus) under --raw-dir.
Run: python -m src.corpus_checks --raw-dir data/raw/sot_corpus/paraphrased_datasets
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

from src.chain_alignment import PARAPHRASERS
from src.preprocessing import DATASETS

ROOT = Path(__file__).resolve().parent.parent
WORD = re.compile(r"[a-z']+")


def jaccard(a: str, b: str) -> float:
    x, y = set(WORD.findall(str(a).lower())), set(WORD.findall(str(b).lower()))
    return len(x & y) / len(x | y) if x | y else 1.0


def t1_overlap(raw: pd.DataFrame, threshold: float = 0.1) -> pd.DataFrame:
    raw = raw.assign(version_name=raw["version_name"].replace({"orignal": "original"}))
    ids = ["key", "source"]
    original = raw[raw["version_name"].eq("original")].drop_duplicates(ids).set_index(ids)["text"]
    rows = []
    for name, token in PARAPHRASERS.items():
        t1 = raw[raw["version_name"].eq(token)].drop_duplicates(ids).set_index(ids)["text"]
        keys = t1.index.intersection(original.index)
        scores = pd.Series([jaccard(original[k], t1[k]) for k in keys], dtype=float)
        rows.append({"paraphraser": name, "n_t1": len(keys), "median_word_jaccard": scores.median(),
                     f"share_word_jaccard_lt_{threshold}": (scores < threshold).mean(),
                     "share_duplicate_t1_text": t1.duplicated(keep=False).mean()})
    return pd.DataFrame(rows)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/paraphrased_datasets")
    parser.add_argument("--output", type=Path, default=ROOT / "data/results/final/raw_t1_overlap.csv")
    args = parser.parse_args(argv)
    frames = []
    for dataset in DATASETS:
        raw = pd.read_csv(args.raw_dir / f"{dataset}_paraphrased.csv")
        frames.append(t1_overlap(raw).assign(dataset=dataset))
    result = pd.concat(frames, ignore_index=True)
    result = result[["dataset"] + [c for c in result.columns if c != "dataset"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.pivot(index="dataset", columns="paraphraser", values="share_word_jaccard_lt_0.1").round(3).to_string())


if __name__ == "__main__":
    main()

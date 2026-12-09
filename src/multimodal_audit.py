"""RQ1 multi-modal similarity audit: skin vs. skeleton vs. meaning vs. style.

Every rewrite T1-T3 is compared with its own original T0 for all complete
chains in ``data/processed/update2_chains.pkl`` (seven datasets, Human and
LLM sources, seven paraphraser settings).

Metric families
---------------
* **skin** (vocabulary): sentence BLEU, word 1/2/3-gram overlap F1 and, on a
  stratified sample, ROUGE-L F1.
* **skeleton** (structure): UPOS 1/2/3-gram overlap F1, dependency-triple
  (head POS, relation, child POS) overlap F1, POS-distribution total-variation
  distance and absolute dependency-depth change.
* **meaning**: SBERT cosine (all-MiniLM-L6-v2, length-weighted mean of
  160-word windows so long documents are not truncated) and, on the sample,
  BERTScore F1.
* **style**: the five Update 1 stylometric features, as the bounded distance
  |a - b| / (|a| + |b|) (one minus the Update 1 retention).

Word and POS n-grams are built from the *same* spaCy token stream (all
non-space tokens), so "skin" and "skeleton" differ only in the view of each
token: its lowercase form vs. its UPOS tag.

Common scale
------------
Each metric is turned into a departure D >= 0 with D(T0, T0) = 0 (1 - s for
similarities, the distance itself otherwise). Raw departures are not
comparable across metrics, so each is divided by a **chance baseline** B: the
mean departure between two *unrelated* originals from the same dataset
(random T0 pairs with different group_id). The normalized departure

    D~ = D(T0, Tg) / B_dataset

is 0 when Tg is identical to T0 and 1 when Tg is as different from T0 as an
unrelated same-domain document. Two summaries answer "which planks are
replaced first":

* **magnitude**: mean D~ at T1, T2 and T3;
* **timing**: front-load share = sum D~(T1) / sum D~(T3) over the same chains,
  i.e. the fraction of the total T0->T3 departure already reached at T1.

Confidence intervals are percentile intervals from a group_id-clustered
bootstrap. This script writes two rankings: one pooling the four canonical
paraphrasers (ChatGPT, PaLM, Dipper, Pegasus(full)) and one pooling all seven
settings. The paper and dashboard use the all-seven ranking
(src/rq1_all_settings.py saves it, with its figure, under final_all7/); the canonical
one is a robustness check. Dipper(high) rewrites are largely unrelated to their
T0 (SBERT cosine near zero), so it raises the pooled departures and is also
reported separately.

Run
---
    python -m src.multimodal_audit                      # full corpus
    python -m src.multimodal_audit --limit-origins 60   # quick sample run

The expensive steps (spaCy parsing, SBERT, BERTScore) are cached under
``data/cache/multimodal_audit/<cache_id>/`` and resume after interruption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from spacy.language import Language

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1

ORIGIN_ID = ["dataset", "key", "source"]
CHAIN_ID = ORIGIN_ID + ["paraphraser"]
META_COLS = ["dataset", "key", "source", "source_group", "paraphraser", "group_id"]
STAGES = ["t1", "t2", "t3"]
ALL_STAGES = ["t0"] + STAGES
NGRAM_ORDERS = (1, 2, 3)

SBERT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SBERT_WINDOW_WORDS = 160
BERTSCORE_MODEL = "distilbert-base-uncased"
SPACY_MODEL = "en_core_web_sm"

UPOS = [
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM",
    "PART", "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
]
POS_COLUMNS = [f"pos_{tag}" for tag in UPOS]
STYLE_FEATURES = [
    "type_token_ratio", "sentence_length_mean", "sentence_length_variance",
    "punctuation_frequency", "average_word_length",
]

# name -> (family, display label, kind). kind "similarity": D = 1 - s;
# kind "distance": D = value.
METRICS: dict[str, tuple[str, str, str]] = {
    "bleu": ("skin", "BLEU", "similarity"),
    "word_1gram_f1": ("skin", "Word unigram overlap", "similarity"),
    "word_2gram_f1": ("skin", "Word bigram overlap", "similarity"),
    "word_3gram_f1": ("skin", "Word trigram overlap", "similarity"),
    "rougeL_f1": ("skin", "ROUGE-L F1 (sample)", "similarity"),
    "pos_1gram_f1": ("skeleton", "POS unigram overlap", "similarity"),
    "pos_2gram_f1": ("skeleton", "POS bigram overlap", "similarity"),
    "pos_3gram_f1": ("skeleton", "POS trigram overlap", "similarity"),
    "dep_triple_f1": ("skeleton", "Dependency-triple overlap", "similarity"),
    "pos_tv": ("skeleton", "POS distribution (TV)", "distance"),
    "dependency_depth_absdiff": ("skeleton", "Dependency depth |Δ|", "distance"),
    "sbert_cosine": ("meaning", "SBERT cosine", "similarity"),
    "bertscore_f1": ("meaning", "BERTScore F1 (sample)", "similarity"),
    "type_token_ratio_dist": ("style", "Type-token ratio", "distance"),
    "sentence_length_mean_dist": ("style", "Mean sentence length", "distance"),
    "sentence_length_variance_dist": ("style", "Sentence-length variance", "distance"),
    "punctuation_frequency_dist": ("style", "Punctuation frequency", "distance"),
    "average_word_length_dist": ("style", "Average word length", "distance"),
}
SAMPLE_ONLY = {"rougeL_f1", "bertscore_f1"}
# The four paraphrasers named in the project brief (standard settings).
CANONICAL = ["ChatGPT", "PaLM", "Dipper", "Pegasus(full)"]
FAMILIES = ["skin", "skeleton", "meaning", "style"]
LEXSTRUCT_COLUMNS = (
    ["bleu"]
    + [f"word_{n}gram_f1" for n in NGRAM_ORDERS]
    + [f"pos_{n}gram_f1" for n in NGRAM_ORDERS]
    + ["dep_triple_f1"]
)


# ---------------------------------------------------------------------------
# Pure metric helpers
# ---------------------------------------------------------------------------

def ngram_counts(sequence, n: int) -> Counter:
    """Multiset of contiguous n-grams."""
    if len(sequence) < n:
        return Counter()
    return Counter(zip(*(sequence[i:] for i in range(n))))


def overlap_f1(reference: Counter, candidate: Counter) -> float:
    """Clipped multiset overlap F1 (ROUGE-N style); 1 if both are empty."""
    total_ref = sum(reference.values())
    total_cand = sum(candidate.values())
    if total_ref == 0 and total_cand == 0:
        return 1.0
    if total_ref == 0 or total_cand == 0:
        return 0.0
    shared = sum((reference & candidate).values())
    return 2.0 * shared / (total_ref + total_cand)


def doc_profile(doc) -> dict[str, Counter]:
    """Word, POS and dependency-triple bags from one parsed document."""
    tokens = [token for token in doc if not token.is_space]
    words = [token.lower_ for token in tokens]
    tags = [token.pos_ for token in tokens]
    profile = {f"word_{n}": ngram_counts(words, n) for n in NGRAM_ORDERS}
    profile.update({f"pos_{n}": ngram_counts(tags, n) for n in NGRAM_ORDERS})
    profile["dep"] = Counter(
        (token.head.pos_, token.dep_, token.pos_)
        for token in tokens
        if token.dep_ != "ROOT"
    )
    return profile


def compare_profiles(reference: dict, candidate: dict) -> dict[str, float]:
    scores = {}
    for n in NGRAM_ORDERS:
        scores[f"word_{n}gram_f1"] = overlap_f1(reference[f"word_{n}"], candidate[f"word_{n}"])
        scores[f"pos_{n}gram_f1"] = overlap_f1(reference[f"pos_{n}"], candidate[f"pos_{n}"])
    scores["dep_triple_f1"] = overlap_f1(reference["dep"], candidate["dep"])
    return scores


def feature_distances(reference: pd.DataFrame, candidate: pd.DataFrame) -> pd.DataFrame:
    """Distances between aligned rows of two feature tables."""
    ref_pos = reference[POS_COLUMNS].to_numpy(dtype=float)
    cand_pos = candidate[POS_COLUMNS].to_numpy(dtype=float)
    result = {
        "pos_tv": 0.5 * np.abs(ref_pos - cand_pos).sum(axis=1),
        "dependency_depth_absdiff": np.abs(
            reference["dependency_depth"].to_numpy(dtype=float)
            - candidate["dependency_depth"].to_numpy(dtype=float)
        ),
    }
    for feature in STYLE_FEATURES:
        a = reference[feature].to_numpy(dtype=float)
        b = candidate[feature].to_numpy(dtype=float)
        denominator = np.abs(a) + np.abs(b)
        with np.errstate(invalid="ignore", divide="ignore"):
            distance = np.abs(a - b) / denominator
        distance = np.where(denominator == 0, 0.0, distance)
        distance[np.isnan(a) | np.isnan(b)] = np.nan
        result[f"{feature}_dist"] = distance
    return pd.DataFrame(result, index=candidate.index)


def departure(values: ArrayLike, metric: str) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 - values if METRICS[metric][2] == "similarity" else values


def window_text(text: str, window: int = SBERT_WINDOW_WORDS) -> list[str]:
    words = str(text).split()
    if not words:
        return [""]
    return [" ".join(words[i:i + window]) for i in range(0, len(words), window)]


def cluster_bootstrap_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    groups: np.ndarray,
    samples: int = 1000,
    random_state: int = 42,
) -> tuple[float, float, float]:
    """Point estimate and 95% interval of sum(num) / sum(den), resampling groups.

    Rows with a missing numerator or denominator are dropped first.
    """
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    valid = ~(np.isnan(numerator) | np.isnan(denominator))
    if not valid.any():
        return np.nan, np.nan, np.nan
    codes, _ = pd.factorize(np.asarray(groups)[valid])
    group_num = np.bincount(codes, weights=numerator[valid])
    group_den = np.bincount(codes, weights=denominator[valid])
    total_den = group_den.sum()
    point = group_num.sum() / total_den if total_den else np.nan
    if samples <= 0 or len(group_num) < 2:
        return float(point), np.nan, np.nan
    rng = np.random.default_rng(random_state)
    estimates = []
    for start in range(0, samples, 250):
        size = min(250, samples - start)
        index = rng.integers(0, len(group_num), size=(size, len(group_num)))
        num = group_num[index].sum(axis=1)
        den = group_den[index].sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            estimates.append(num / den)
    estimates = np.concatenate(estimates)
    low, high = np.nanquantile(estimates, [0.025, 0.975])
    return float(point), float(low), float(high)


# ---------------------------------------------------------------------------
# Pair construction
# ---------------------------------------------------------------------------

def limit_to_origins(chains: pd.DataFrame, n_origins: int, seed: int = 42) -> pd.DataFrame:
    """Keep every chain of a random subset of original documents."""
    origins = chains[ORIGIN_ID].drop_duplicates()
    chosen = origins.sample(min(n_origins, len(origins)), random_state=seed)
    return chains.merge(chosen, on=ORIGIN_ID, how="inner")


def build_text_index(chains: pd.DataFrame) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Deduplicate texts; return the unique texts and per-stage text ids."""
    stacked = pd.concat([chains[stage] for stage in ALL_STAGES], ignore_index=True)
    codes, uniques = pd.factorize(stacked, sort=False)
    n = len(chains)
    ids = {stage: codes[i * n:(i + 1) * n] for i, stage in enumerate(ALL_STAGES)}
    return np.asarray(uniques, dtype=object), ids


def build_chain_pairs(chains: pd.DataFrame, ids: dict[str, np.ndarray]) -> pd.DataFrame:
    frames = []
    for stage in STAGES:
        frame = chains[["chain_idx"] + META_COLS].copy()
        frame["stage"] = stage
        frame["ref_id"] = ids["t0"]
        frame["cand_id"] = ids[stage]
        frames.append(frame)
    pairs = pd.concat(frames, ignore_index=True)
    pairs["kind"] = "chain"
    return pairs


def build_random_pairs(
    chains: pd.DataFrame,
    ids: dict[str, np.ndarray],
    per_dataset: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Pairs of unrelated originals (different group_id) within each dataset."""
    origins = (
        chains[ORIGIN_ID + ["group_id"]]
        .assign(text_id=ids["t0"])
        .drop_duplicates(ORIGIN_ID)
        .reset_index(drop=True)
    )
    rng = np.random.default_rng(seed)
    frames = []
    for dataset, part in origins.groupby("dataset", sort=True):
        if part["group_id"].nunique() < 2:
            continue
        a = rng.integers(0, len(part), size=per_dataset * 4)
        b = rng.integers(0, len(part), size=per_dataset * 4)
        groups = part["group_id"].to_numpy()
        texts = part["text_id"].to_numpy()
        keep = (groups[a] != groups[b]) & (texts[a] != texts[b])
        a, b = a[keep][:per_dataset], b[keep][:per_dataset]
        frames.append(pd.DataFrame({
            "dataset": dataset,
            "key": part["key"].to_numpy()[a],
            "source": part["source"].to_numpy()[a],
            "cand_key": part["key"].to_numpy()[b],
            "cand_source": part["source"].to_numpy()[b],
            "group_id": groups[a],
            "cand_group_id": groups[b],
            "ref_id": texts[a],
            "cand_id": texts[b],
        }))
    pairs = pd.concat(frames, ignore_index=True)
    pairs["kind"] = "random"
    pairs["stage"] = "random"
    return pairs


# ---------------------------------------------------------------------------
# Step 1: lexical + structural overlap (spaCy, multiprocess, cached)
# ---------------------------------------------------------------------------

_NLP: Language | None = None


def _init_worker() -> Language:
    global _NLP
    import spacy

    _NLP = spacy.load(SPACY_MODEL, disable=["ner", "lemmatizer"])
    return _NLP


def score_pair_chunk(task: tuple[list[int], list[str], list[str]]) -> pd.DataFrame:
    """Score (reference, candidate) text pairs; parses each unique text once."""
    import sacrebleu

    nlp = _NLP if _NLP is not None else _init_worker()
    pair_ids, references, candidates = task
    unique = list(dict.fromkeys(list(references) + list(candidates)))
    profiles = {
        text: doc_profile(doc)
        for text, doc in zip(unique, nlp.pipe(unique, batch_size=32))
    }
    rows = []
    for pair_id, reference, candidate in zip(pair_ids, references, candidates):
        row = {
            "pair_id": pair_id,
            "bleu": sacrebleu.sentence_bleu(candidate, [reference]).score / 100.0,
        }
        row.update(compare_profiles(profiles[reference], profiles[candidate]))
        rows.append(row)
    return pd.DataFrame(rows)


def read_frame(path: Path) -> pd.DataFrame:
    """Load a pickled DataFrame; pd.read_pickle can return any object, so check it."""
    frame = pd.read_pickle(path)
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{path} must contain a DataFrame, not {type(frame).__name__}")
    return frame


def _atomic_pickle(frame: pd.DataFrame, path: Path) -> None:
    temporary = path.with_name(path.name + ".tmp")
    frame.to_pickle(temporary)
    temporary.replace(path)


def run_lexstruct(
    pairs: pd.DataFrame,
    texts: np.ndarray,
    cache_dir: Path,
    workers: int,
    origins_per_chunk: int = 100,
    random_pairs_per_chunk: int = 2000,
) -> pd.DataFrame:
    cache_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, pd.DataFrame]] = []

    chain_pairs = pairs[pairs["kind"].eq("chain")]
    origin_index = chain_pairs.groupby(ORIGIN_ID, sort=True).ngroup()
    for chunk, part in chain_pairs.groupby(origin_index // origins_per_chunk, sort=True):
        tasks.append((f"chain_{chunk:05d}", part))
    random_pairs = pairs[pairs["kind"].eq("random")].reset_index(drop=True)
    for start in range(0, len(random_pairs), random_pairs_per_chunk):
        tasks.append((
            f"random_{start // random_pairs_per_chunk:05d}",
            random_pairs.iloc[start:start + random_pairs_per_chunk],
        ))

    def payload(part: pd.DataFrame):
        return (
            part["pair_id"].tolist(),
            texts[part["ref_id"].to_numpy()].tolist(),
            texts[part["cand_id"].to_numpy()].tolist(),
        )

    todo = [(name, part) for name, part in tasks if not (cache_dir / f"{name}.pkl").exists()]
    print(f"[lexstruct] {len(tasks)} chunks, {len(todo)} to compute, workers={workers}", flush=True)
    started = time.time()
    if todo and workers <= 1:
        for done, (name, part) in enumerate(todo, start=1):
            _atomic_pickle(score_pair_chunk(payload(part)), cache_dir / f"{name}.pkl")
            print(f"[lexstruct] {done}/{len(todo)} ({time.time() - started:.0f}s)", flush=True)
    elif todo:
        context = mp.get_context("spawn")
        with ProcessPoolExecutor(
            max_workers=workers, mp_context=context, initializer=_init_worker
        ) as executor:
            futures = {
                executor.submit(score_pair_chunk, payload(part)): name
                for name, part in todo
            }
            for done, future in enumerate(as_completed(futures), start=1):
                name = futures[future]
                _atomic_pickle(future.result(), cache_dir / f"{name}.pkl")
                if done % 5 == 0 or done == len(todo):
                    elapsed = time.time() - started
                    eta = elapsed / done * (len(todo) - done)
                    print(
                        f"[lexstruct] {done}/{len(todo)} chunks "
                        f"({elapsed / 60:.1f} min, ~{eta / 60:.1f} min left)",
                        flush=True,
                    )

    scores = pd.concat(
        [read_frame(cache_dir / f"{name}.pkl") for name, _ in tasks],
        ignore_index=True,
    )
    if scores["pair_id"].duplicated().any() or len(scores) != len(pairs):
        raise AssertionError("Lexical/structural scores do not cover every pair exactly once")
    return scores


# ---------------------------------------------------------------------------
# Step 2: SBERT (document embeddings, cached)
# ---------------------------------------------------------------------------

def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def encode_documents(model, texts, batch_size: int = 64) -> np.ndarray:
    """Length-weighted mean of normalized window embeddings, re-normalized."""
    windows, owners, weights = [], [], []
    for index, text in enumerate(texts):
        for chunk in window_text(text):
            windows.append(chunk)
            owners.append(index)
            weights.append(max(len(chunk.split()), 1))
    embeddings = model.encode(
        windows,
        batch_size=batch_size,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    pooled = np.zeros((len(texts), embeddings.shape[1]), dtype=np.float32)
    np.add.at(pooled, np.asarray(owners), embeddings * np.asarray(weights, dtype=np.float32)[:, None])
    pooled /= np.clip(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12, None)
    return pooled


def run_sbert(
    texts: np.ndarray,
    cache_dir: Path,
    device: str,
    batch_size: int = 64,
    chunk_size: int = 20000,
) -> np.ndarray:
    cache_dir.mkdir(parents=True, exist_ok=True)
    model = None
    parts = []
    started = time.time()
    starts = list(range(0, len(texts), chunk_size))
    for number, start in enumerate(starts, start=1):
        path = cache_dir / f"sbert_{start:07d}.npy"
        if not path.exists():
            if model is None:
                from sentence_transformers import SentenceTransformer

                model = SentenceTransformer(SBERT_MODEL, device=device)
            embeddings = encode_documents(model, texts[start:start + chunk_size], batch_size)
            temporary = path.with_name(path.stem + ".tmp.npy")
            np.save(temporary, embeddings.astype(np.float16))
            temporary.replace(path)
            print(
                f"[sbert] {number}/{len(starts)} chunks ({(time.time() - started) / 60:.1f} min)",
                flush=True,
            )
        parts.append(np.load(path))
    embeddings = np.vstack(parts)
    if len(embeddings) != len(texts):
        raise AssertionError("SBERT cache does not match the text index")
    return embeddings


def pair_cosines(embeddings: np.ndarray, ref_ids, cand_ids, batch: int = 50000) -> np.ndarray:
    ref_ids, cand_ids = np.asarray(ref_ids), np.asarray(cand_ids)
    out = np.empty(len(ref_ids), dtype=np.float64)
    for start in range(0, len(ref_ids), batch):
        a = embeddings[ref_ids[start:start + batch]].astype(np.float32)
        b = embeddings[cand_ids[start:start + batch]].astype(np.float32)
        out[start:start + batch] = (a * b).sum(axis=1)
    return out


# ---------------------------------------------------------------------------
# Step 3: BERTScore + ROUGE-L on a stratified sample (cached)
# ---------------------------------------------------------------------------

def select_stratified_chains(
    chains: pd.DataFrame,
    per_cell: int,
    seed: int = 42,
    by: tuple[str, ...] = ("dataset", "paraphraser"),
) -> np.ndarray:
    shuffled = chains.sample(frac=1.0, random_state=seed)
    picked = shuffled.groupby(list(by), sort=False).head(per_cell)
    return np.sort(picked["chain_idx"].to_numpy())


def select_dashboard_chains(chains: pd.DataFrame, per_cell: int = 3, seed: int = 42) -> np.ndarray:
    """Up to ``per_cell`` Human and ``per_cell`` LLM chains per dataset x paraphraser."""
    return select_stratified_chains(
        chains, per_cell, seed, by=("dataset", "paraphraser", "source_group")
    )


def run_bertscore(
    pairs: pd.DataFrame,
    texts: np.ndarray,
    cache_path: Path,
    device: str,
    batch_size: int = 16,
) -> pd.DataFrame:
    if cache_path.exists():
        cached = read_frame(cache_path)
        if set(cached["pair_id"]) == set(pairs["pair_id"]):
            return cached
    from bert_score import BERTScorer
    from rouge_score import rouge_scorer

    references = texts[pairs["ref_id"].to_numpy()].tolist()
    candidates = texts[pairs["cand_id"].to_numpy()].tolist()
    print(f"[bertscore] {len(pairs):,} sampled pairs on {device}", flush=True)
    started = time.time()
    scorer = BERTScorer(model_type=BERTSCORE_MODEL, lang="en", rescale_with_baseline=False, device=device)
    _, _, f1 = scorer.score(candidates, references, batch_size=batch_size, verbose=False)
    rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_l = [rouge.score(r, c)["rougeL"].fmeasure for r, c in zip(references, candidates)]
    result = pd.DataFrame({
        "pair_id": pairs["pair_id"].to_numpy(),
        "bertscore_f1": f1.detach().cpu().numpy().astype(float),
        "rougeL_f1": rouge_l,
    })
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_pickle(result, cache_path)
    print(f"[bertscore] done ({(time.time() - started) / 60:.1f} min)", flush=True)
    return result


# ---------------------------------------------------------------------------
# Step 4: feature-based distances (from update2_features.pkl)
# ---------------------------------------------------------------------------

def attach_feature_distances(pairs: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    features = features.assign(stage=features["stage"].str.lower())
    by_chain = features.set_index(CHAIN_ID + ["stage"]).sort_index()
    t0 = features[features["stage"].eq("t0")].drop_duplicates(ORIGIN_ID).set_index(ORIGIN_ID)

    chain_pairs = pairs[pairs["kind"].eq("chain")]
    ref_index = pd.MultiIndex.from_arrays(
        [chain_pairs[c] for c in CHAIN_ID] + [np.full(len(chain_pairs), "t0")]
    )
    cand_index = pd.MultiIndex.from_frame(chain_pairs[CHAIN_ID + ["stage"]])
    chain_dist = feature_distances(
        by_chain.reindex(ref_index).reset_index(drop=True),
        by_chain.reindex(cand_index).reset_index(drop=True),
    )
    chain_dist.index = chain_pairs.index

    random_pairs = pairs[pairs["kind"].eq("random")]
    ref = t0.reindex(pd.MultiIndex.from_frame(random_pairs[["dataset", "key", "source"]]))
    cand = t0.reindex(pd.MultiIndex.from_arrays(
        [random_pairs["dataset"], random_pairs["cand_key"], random_pairs["cand_source"]]
    ))
    random_dist = feature_distances(ref.reset_index(drop=True), cand.reset_index(drop=True))
    random_dist.index = random_pairs.index

    distances = pd.concat([chain_dist, random_dist]).loc[pairs.index]
    missing = distances["pos_tv"].isna().sum()
    if missing:
        raise ValueError(f"{missing} pairs have no matching feature rows")
    return pd.concat([pairs, distances], axis=1)


# ---------------------------------------------------------------------------
# Step 5: normalization, summaries, figures
# ---------------------------------------------------------------------------

def compute_baselines(random_scores: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean chance departure per dataset (rows) and metric (columns)."""
    departures = pd.DataFrame(
        {metric: departure(random_scores[metric], metric) for metric in metrics},
        index=random_scores.index,
    )
    departures["dataset"] = random_scores["dataset"].to_numpy()
    return departures.groupby("dataset")[metrics].mean()


def normalized_departures(
    scores: pd.DataFrame, baselines: pd.DataFrame, metrics: list[str]
) -> pd.DataFrame:
    result = {}
    for metric in metrics:
        base = scores["dataset"].map(baselines[metric]).to_numpy(dtype=float)
        with np.errstate(invalid="ignore", divide="ignore"):
            value = departure(scores[metric], metric) / base
        value[~(base > 0)] = np.nan
        result[metric] = value
    return pd.DataFrame(result, index=scores.index)


def to_wide(scores: pd.DataFrame, normalized: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Chains x stages matrix of normalized departure for one metric."""
    frame = scores[["chain_idx", "group_id", "stage"]].assign(value=normalized[metric].to_numpy())
    wide = frame.pivot(index="chain_idx", columns="stage", values="value").reindex(columns=STAGES)
    groups = frame.drop_duplicates("chain_idx").set_index("chain_idx")["group_id"]
    wide["group_id"] = groups.reindex(wide.index).to_numpy()
    return wide


def summarize(
    scores: pd.DataFrame,
    normalized: pd.DataFrame,
    metrics: list[str],
    bootstrap_samples: int = 1000,
    seed: int = 42,
    bootstrap_scopes: tuple[str, ...] = ("canonical", "all", "paraphraser"),
) -> pd.DataFrame:
    """Scopes: canonical (4 brief paraphrasers), all (7 settings), and splits by
    paraphraser, dataset and source_group (all 7 settings)."""
    scopes = [("canonical", None), ("all", None), ("paraphraser", "paraphraser"),
              ("dataset", "dataset"), ("source_group", "source_group")]
    rows = []
    for scope, column in scopes:
        if scope == "canonical":
            index = scores.index[scores["paraphraser"].isin(CANONICAL)]
            parts = [("4 canonical", index)] if len(index) else []
        elif column is None:
            parts = [("all", scores.index)]
        else:
            parts = [(value, index) for value, index in scores.groupby(column).groups.items()]
        for value, index in parts:
            subset = scores.loc[index]
            sub_norm = normalized.loc[index]
            samples = bootstrap_samples if scope in bootstrap_scopes else 0
            for metric_number, metric in enumerate(metrics):
                family, label, kind = METRICS[metric]
                wide = to_wide(subset, sub_norm, metric)
                groups = wide["group_id"].to_numpy()
                for stage_number, stage in enumerate(STAGES):
                    stage_rows = subset["stage"].eq(stage)
                    raw = subset.loc[stage_rows, metric].astype(float)
                    point, low, high = cluster_bootstrap_ratio(
                        wide[stage].to_numpy(), np.ones(len(wide)), groups,
                        samples=samples, random_state=seed + 31 * metric_number + stage_number,
                    )
                    rows.append({
                        "scope": scope, "value": value, "metric": metric, "family": family,
                        "label": label, "kind": kind, "stage": stage.upper(),
                        "n": int(raw.notna().sum()),
                        "n_groups": int(subset.loc[stage_rows & subset[metric].notna(), "group_id"].nunique()),
                        "raw_mean": float(raw.mean()),
                        "departure_mean": float(np.nanmean(departure(raw, metric))) if raw.notna().any() else np.nan,
                        "normalized_departure": point,
                        "normalized_departure_ci_low": low,
                        "normalized_departure_ci_high": high,
                    })
                share, share_low, share_high = cluster_bootstrap_ratio(
                    wide["t1"].to_numpy(), wide["t3"].to_numpy(), groups,
                    samples=samples, random_state=seed + 31 * metric_number + 7,
                )
                rows.append({
                    "scope": scope, "value": value, "metric": metric, "family": family,
                    "label": label, "kind": kind, "stage": "T1/T3",
                    "n": int((wide["t1"].notna() & wide["t3"].notna()).sum()),
                    "n_groups": int(pd.Series(groups[(wide["t1"].notna() & wide["t3"].notna()).to_numpy()]).nunique()),
                    "raw_mean": np.nan, "departure_mean": np.nan,
                    "normalized_departure": share,
                    "normalized_departure_ci_low": share_low,
                    "normalized_departure_ci_high": share_high,
                })
    return pd.DataFrame(rows)


def fragility_table(summary: pd.DataFrame, scope: str = "all") -> pd.DataFrame:
    """One row per metric (pooled over the scope's chains), ranked by T1 departure."""
    overall = summary[summary["scope"].eq(scope)]
    table = overall.pivot(index="metric", columns="stage", values="normalized_departure")
    low = overall.pivot(index="metric", columns="stage", values="normalized_departure_ci_low")
    high = overall.pivot(index="metric", columns="stage", values="normalized_departure_ci_high")
    raw = overall[overall["stage"].ne("T1/T3")].pivot(index="metric", columns="stage", values="raw_mean")
    n = overall[overall["stage"].eq("T1")].set_index("metric")["n"]
    result = pd.DataFrame({
        "family": [METRICS[m][0] for m in table.index],
        "label": [METRICS[m][1] for m in table.index],
        "norm_departure_t1": table["T1"], "norm_departure_t1_ci_low": low["T1"],
        "norm_departure_t1_ci_high": high["T1"],
        "norm_departure_t2": table["T2"],
        "norm_departure_t3": table["T3"], "norm_departure_t3_ci_low": low["T3"],
        "norm_departure_t3_ci_high": high["T3"],
        "front_load_share": table["T1/T3"], "front_load_share_ci_low": low["T1/T3"],
        "front_load_share_ci_high": high["T1/T3"],
        "raw_t1": raw["T1"], "raw_t2": raw["T2"], "raw_t3": raw["T3"],
        "n_pairs_per_stage": n,
        "sample_only": [m in SAMPLE_ONLY for m in table.index],
    }, index=table.index).rename_axis("metric").reset_index()
    result = result.sort_values("norm_departure_t1", ascending=False).reset_index(drop=True)
    result.insert(0, "rank_t1", np.arange(1, len(result) + 1))
    return result


# Reference categorical palette (light mode), slots 1-4 in fixed order.
FAMILY_COLORS = {"skin": "#2a78d6", "skeleton": "#eb6834", "meaning": "#1baf7a", "style": "#eda100"}
FAMILY_MARKERS = {"skin": "o", "skeleton": "s", "meaning": "D", "style": "^"}
INK, INK_SECONDARY, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style_axis(ax) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelcolor=INK)


def plot_fragility(table: pd.DataFrame, output: Path, subtitle: str = "") -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data = table.sort_values("norm_departure_t1", ascending=True).reset_index(drop=True)
    y = np.arange(len(data))
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(12, 0.42 * len(data) + 2.2), sharey=True,
        gridspec_kw={"width_ratios": [1.6, 1]},
    )
    for i, row in data.iterrows():
        color, marker = FAMILY_COLORS[row.family], FAMILY_MARKERS[row.family]
        left.plot([row.norm_departure_t1, row.norm_departure_t3], [i, i], color=color, linewidth=2, alpha=0.45)
        left.errorbar(
            row.norm_departure_t1, i,
            xerr=[[row.norm_departure_t1 - row.norm_departure_t1_ci_low],
                  [row.norm_departure_t1_ci_high - row.norm_departure_t1]],
            fmt=marker, color=color, markersize=8, markerfacecolor="white", markeredgewidth=2, capsize=2,
        )
        left.plot(row.norm_departure_t2, i, marker="|", color=color, markersize=10, markeredgewidth=2)
        left.plot(row.norm_departure_t3, i, marker=marker, color=color, markersize=8)
        right.barh(i, row.front_load_share, color=color, height=0.6)
        if np.isfinite(row.front_load_share_ci_low):
            right.errorbar(
                row.front_load_share, i,
                xerr=[[row.front_load_share - row.front_load_share_ci_low],
                      [row.front_load_share_ci_high - row.front_load_share]],
                fmt="none", ecolor=INK_SECONDARY, capsize=2, linewidth=1,
            )
        label_x = np.nanmax([row.front_load_share, row.front_load_share_ci_high])
        right.text(label_x + 0.03, i, f"{row.front_load_share:.2f}",
                   va="center", fontsize=8, color=INK_SECONDARY)
    labels = data["label"].tolist()
    left.set_yticks(y, labels)
    left.axvline(1.0, color=INK_SECONDARY, linestyle=":", linewidth=1)
    left.text(1.0, len(data) - 0.3, " unrelated text", fontsize=8, color=INK_SECONDARY, va="bottom")
    left.set_xlabel("Departure from T0, relative to an unrelated same-domain text (0 = identical, 1 = unrelated)")
    left.set_title("How much of each plank is replaced", loc="left", color=INK, fontsize=11)
    right.set_xlim(0, max(1.15, float(np.nanmax(data["front_load_share_ci_high"].fillna(data["front_load_share"]))) + 0.1))
    right.axvline(1.0, color=INK_SECONDARY, linestyle=":", linewidth=1)
    right.set_xlabel("Share of the T0→T3 departure already reached at T1")
    right.set_title("How early it is replaced", loc="left", color=INK, fontsize=11)
    for ax in (left, right):
        _style_axis(ax)
    handles = [Line2D([], [], color=FAMILY_COLORS[f], marker=FAMILY_MARKERS[f], linestyle="", markersize=8,
                      label=f.capitalize()) for f in FAMILIES]
    handles += [
        Line2D([], [], color=INK_SECONDARY, marker="o", markerfacecolor="white", linestyle="", label="T1 (95% CI)"),
        Line2D([], [], color=INK_SECONDARY, marker="|", linestyle="", markersize=10, label="T2"),
        Line2D([], [], color=INK_SECONDARY, marker="o", linestyle="", label="T3"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=9)
    fig.suptitle("RQ1: Which linguistic planks are replaced first? (sorted by T1 departure)"
                 + (f"\n{subtitle}" if subtitle else ""),
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


SKELETON_VS_SKIN = [
    ("word_2gram_f1", "Skin: word bigrams", "skin", "-"),
    ("pos_2gram_f1", "Skeleton: POS bigrams", "skeleton", "-"),
    ("dep_triple_f1", "Skeleton: dependency triples", "skeleton", "--"),
    ("sbert_cosine", "Meaning: SBERT", "meaning", "-"),
]


def plot_skeleton_vs_skin(summary: pd.DataFrame, output: Path, pooled: str = "canonical") -> None:
    """First panel pools the scope's chains (canonical = 4 brief paraphrasers, all = 7 settings)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pooled_value = {"canonical": "4 canonical", "all": "all"}[pooled]
    panels = [(pooled, pooled_value)] + [
        ("paraphraser", value)
        for value in sorted(summary.loc[summary["scope"].eq("paraphraser"), "value"].unique())
    ]
    columns = 4
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(14, 3.3 * rows), sharex=True, sharey=True, squeeze=False)
    staged = summary[summary["stage"].isin(["T1", "T2", "T3"])]
    for ax, (scope, value) in zip(axes.flat, panels):
        part = staged[staged["scope"].eq(scope) & staged["value"].eq(value)]
        for metric, label, family, linestyle in SKELETON_VS_SKIN:
            series = part[part["metric"].eq(metric)].set_index("stage")["normalized_departure"]
            yvalues = [0.0] + [series.get(s, np.nan) for s in ["T1", "T2", "T3"]]
            ax.plot(range(4), yvalues, color=FAMILY_COLORS[family], linestyle=linestyle, linewidth=2,
                    marker=FAMILY_MARKERS[family], markersize=6, label=label)
        title = {"canonical": "4 canonical paraphrasers", "all": "All 7 settings pooled"}.get(scope, value)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
        ax.set_xticks(range(4), ["T0", "T1", "T2", "T3"])
        ax.axhline(1.0, color=INK_SECONDARY, linestyle=":", linewidth=1)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized departure\n(1 = unrelated text)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle("Skeleton vs. skin: structural and lexical departure from T0, on a chance-normalized scale",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 6: dashboard sample export
# ---------------------------------------------------------------------------

def export_dashboard_sample(
    chains: pd.DataFrame,
    features: pd.DataFrame,
    scores: pd.DataFrame,
    normalized: pd.DataFrame,
    chain_indices: np.ndarray,
    metrics: list[str],
    output_dir: Path,
) -> Path:
    """Long table (one row per chain x stage, T0-T3) for the Streamlit app."""
    selected = chains[chains["chain_idx"].isin(chain_indices)]
    long = selected.melt(
        id_vars=["chain_idx"] + META_COLS, value_vars=ALL_STAGES, var_name="stage", value_name="text"
    )
    feature_columns = POS_COLUMNS + ["dependency_depth"] + STYLE_FEATURES
    feats = features.assign(stage=features["stage"].str.lower())[CHAIN_ID + ["stage"] + feature_columns]
    long = long.merge(feats, on=CHAIN_ID + ["stage"], how="left", validate="one_to_one")

    metric_frame = scores[["chain_idx", "stage"] + metrics].copy()
    for metric in metrics:
        metric_frame[f"norm_{metric}"] = normalized[metric].to_numpy()
    long = long.merge(metric_frame, on=["chain_idx", "stage"], how="left", validate="one_to_one")
    t0 = long["stage"].eq("t0")
    for metric in metrics:
        long.loc[t0, metric] = 1.0 if METRICS[metric][2] == "similarity" else 0.0
        long.loc[t0, f"norm_{metric}"] = 0.0
    long["chain_id"] = long["dataset"] + "::" + long["key"] + "::" + long["source"] + "::" + long["paraphraser"]
    long = long.sort_values(["chain_idx", "stage"]).reset_index(drop=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sample.parquet"
    long.to_parquet(path, index=False)
    schema = {
        "description": "Dashboard sample: one row per chain x stage (t0-t3).",
        "n_chains": int(long["chain_idx"].nunique()),
        "n_rows": int(len(long)),
        "id_columns": ["chain_id", "chain_idx"] + META_COLS + ["stage"],
        "text_column": "text",
        "feature_columns": feature_columns,
        "metric_columns": {
            m: {"family": METRICS[m][0], "label": METRICS[m][1], "kind": METRICS[m][2],
                "meaning": "similarity to T0 (T0 = 1)" if METRICS[m][2] == "similarity"
                else "distance from T0 (T0 = 0)"}
            for m in metrics
        },
        "normalized_columns": {
            f"norm_{m}": "departure from T0 / chance departure between unrelated same-dataset originals"
            for m in metrics
        },
        "notes": "rougeL_f1 and bertscore_f1 are computed for every dashboard chain.",
    }
    (output_dir / "schema.json").write_text(json.dumps(schema, indent=2) + "\n")
    size_mb = path.stat().st_size / 1e6
    print(f"[dashboard] {schema['n_chains']} chains, {len(long)} rows, {size_mb:.1f} MB -> {path}", flush=True)
    if size_mb > 20:
        print("[dashboard] warning: sample exceeds 20 MB; lower --dashboard-per-cell", flush=True)
    return path


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def cache_key(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:16]


def run(args: argparse.Namespace) -> dict:
    started = time.time()
    timings: dict[str, float] = {}
    limited = args.limit_origins is not None
    suffix = "_sample" if limited else ""
    results_dir = args.results_dir or ROOT / f"data/results/update3{suffix}"
    figures_dir = args.figures_dir or ROOT / f"figures/update3{suffix}"
    dashboard_dir = args.dashboard_dir or ROOT / f"data/dashboard{suffix}"
    scores_path = ROOT / f"data/processed/update3_multimodal_scores{suffix}.parquet"

    chains = read_frame(args.chains)
    if limited:
        chains = limit_to_origins(chains, args.limit_origins, args.seed)
    chains = chains.reset_index(drop=True)
    chains["chain_idx"] = np.arange(len(chains))
    texts, ids = build_text_index(chains)
    chain_pairs = build_chain_pairs(chains, ids)
    random_pairs = build_random_pairs(chains, ids, args.random_pairs_per_dataset, args.seed)
    pairs = pd.concat([chain_pairs, random_pairs], ignore_index=True)
    pairs["pair_id"] = np.arange(len(pairs))
    print(
        f"{len(chains):,} chains, {len(texts):,} unique texts, {len(chain_pairs):,} chain pairs, "
        f"{len(random_pairs):,} random baseline pairs",
        flush=True,
    )

    import spacy

    settings = {
        "schema": SCHEMA_VERSION,
        "chains_size": args.chains.stat().st_size,
        "chains_mtime": args.chains.stat().st_mtime_ns,
        "limit_origins": args.limit_origins,
        "seed": args.seed,
        "random_pairs_per_dataset": args.random_pairs_per_dataset,
        "origins_per_chunk": args.origins_per_chunk,
        "spacy": spacy.__version__,
    }
    cache_dir = ROOT / "data/cache/multimodal_audit" / cache_key(settings)

    step = time.time()
    lexstruct = run_lexstruct(pairs, texts, cache_dir / "lexstruct", args.workers, args.origins_per_chunk)
    pairs = pairs.merge(lexstruct, on="pair_id", how="left", validate="one_to_one")
    timings["lexstruct_min"] = (time.time() - step) / 60

    device = resolve_device(args.device)
    metrics = [m for m in METRICS if m not in SAMPLE_ONLY]
    if not args.skip_sbert:
        step = time.time()
        embeddings = run_sbert(texts, cache_dir / "sbert", device, args.sbert_batch_size)
        pairs["sbert_cosine"] = pair_cosines(embeddings, pairs["ref_id"], pairs["cand_id"])
        timings["sbert_min"] = (time.time() - step) / 60
    else:
        metrics.remove("sbert_cosine")

    dashboard_chains = select_dashboard_chains(chains, args.dashboard_per_cell, args.seed)
    if not args.skip_bertscore:
        step = time.time()
        sample_chains = np.union1d(
            select_stratified_chains(chains, args.bertscore_per_cell, args.seed), dashboard_chains
        )
        random_sample = (
            pairs[pairs["kind"].eq("random")].groupby("dataset").head(args.bertscore_random_per_dataset)
        )
        sample = pd.concat([
            pairs[pairs["kind"].eq("chain") & pairs["chain_idx"].isin(sample_chains)], random_sample
        ])
        bert_key = cache_key({**settings, "bertscore_model": BERTSCORE_MODEL,
                              "per_cell": args.bertscore_per_cell,
                              "random_per_dataset": args.bertscore_random_per_dataset,
                              "dashboard_per_cell": args.dashboard_per_cell})
        bert = run_bertscore(sample, texts, cache_dir / f"bertscore_{bert_key}.pkl", device)
        pairs = pairs.merge(bert, on="pair_id", how="left", validate="one_to_one")
        metrics += ["rougeL_f1", "bertscore_f1"]
        timings["bertscore_min"] = (time.time() - step) / 60

    step = time.time()
    features = read_frame(args.features)
    pairs = attach_feature_distances(pairs, features)
    timings["features_min"] = (time.time() - step) / 60

    metrics = [m for m in METRICS if m in metrics]  # canonical order
    scores = pairs[pairs["kind"].eq("chain")].reset_index(drop=True)
    scores["chain_idx"] = scores["chain_idx"].astype(int)
    random_scores = pairs[pairs["kind"].eq("random")].reset_index(drop=True)
    baselines = compute_baselines(random_scores, metrics)
    normalized = normalized_departures(scores, baselines, metrics)

    step = time.time()
    summary = summarize(scores, normalized, metrics, args.bootstrap_samples, args.seed)
    table = fragility_table(summary, "canonical")
    table_all = fragility_table(summary, "all")
    timings["summary_min"] = (time.time() - step) / 60

    results_dir.mkdir(parents=True, exist_ok=True)
    keep = ["chain_idx"] + META_COLS + ["stage"] + metrics
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores[keep].to_parquet(scores_path, index=False)
    random_keep = ["dataset", "key", "source", "cand_key", "cand_source", "group_id", "cand_group_id"] + metrics
    random_scores[random_keep].to_csv(results_dir / "multimodal_random_pairs.csv", index=False)
    baselines.rename_axis("dataset").reset_index().to_csv(results_dir / "multimodal_baselines.csv", index=False)
    summary.to_csv(results_dir / "multimodal_summary.csv", index=False)
    table.to_csv(results_dir / "multimodal_fragility_ranking.csv", index=False)
    table_all.to_csv(results_dir / "multimodal_fragility_ranking_all7.csv", index=False)

    plot_fragility(table, figures_dir / "fragility_ranking.png",
                   "4 canonical paraphrasers (ChatGPT, PaLM, Dipper, Pegasus(full)), all 7 datasets and sources")
    plot_fragility(table_all, figures_dir / "fragility_ranking_all7.png",
                   "All 7 paraphraser settings (includes Dipper(high), whose rewrites are largely unrelated to T0)")
    plot_skeleton_vs_skin(summary, figures_dir / "skeleton_vs_skin.png")
    export_dashboard_sample(chains, features, scores, normalized, dashboard_chains, metrics, dashboard_dir)

    metadata = {
        "limited_run": limited,
        "n_chains": int(len(chains)),
        "n_unique_texts": int(len(texts)),
        "n_chain_pairs": int(len(scores)),
        "n_random_pairs": int(len(random_scores)),
        "n_sample_pairs": int(scores["bertscore_f1"].notna().sum()) if "bertscore_f1" in scores else 0,
        "metrics": {m: {"family": METRICS[m][0], "label": METRICS[m][1], "kind": METRICS[m][2],
                        "sample_only": m in SAMPLE_ONLY} for m in metrics},
        "tokenization": "spaCy en_core_web_sm, all non-space tokens; words lowercased; UPOS tags",
        "spacy_version": settings["spacy"],
        "bleu": "sacrebleu.sentence_bleu / 100 (13a tokenizer)",
        "rougeL": "rouge_score RougeScorer(['rougeL'], use_stemmer=True), sample only",
        "sbert": {"model": SBERT_MODEL if not args.skip_sbert else None,
                  "window_words": SBERT_WINDOW_WORDS,
                  "pooling": "length-weighted mean of normalized window embeddings, re-normalized"},
        "bertscore": {"model": BERTSCORE_MODEL if not args.skip_bertscore else None,
                      "rescale_with_baseline": False, "per_cell": args.bertscore_per_cell,
                      "random_pairs_per_dataset": args.bertscore_random_per_dataset},
        "device": device,
        "normalization": "departure / mean departure of random same-dataset T0 pairs with different group_id",
        "front_load_share": "sum normalized departure at T1 / sum at T3, chains with both",
        "bootstrap": {"samples": args.bootstrap_samples, "cluster": "group_id",
                      "scopes": ["canonical", "all", "paraphraser"], "interval": "percentile 95%"},
        "headline_scope": {"name": "canonical", "paraphrasers": CANONICAL},
        "random_pairs_per_dataset": args.random_pairs_per_dataset,
        "seed": args.seed,
        "cache_dir": str(cache_dir.relative_to(ROOT)),
        "scores_file": str(scores_path.relative_to(ROOT)),
        "timings_min": {k: round(v, 2) for k, v in timings.items()},
        "total_min": round((time.time() - started) / 60, 2),
    }
    (results_dir / "multimodal_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

    display = table[["rank_t1", "label", "family", "norm_departure_t1", "norm_departure_t3", "front_load_share"]]
    print("\n" + display.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nDone in {metadata['total_min']} min. Results: {results_dir}", flush=True)
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chains", type=Path, default=ROOT / "data/processed/update2_chains.pkl")
    parser.add_argument("--features", type=Path, default=ROOT / "data/processed/update2_features.pkl")
    parser.add_argument("--results-dir", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=None)
    parser.add_argument("--dashboard-dir", type=Path, default=None)
    parser.add_argument("--limit-origins", type=int, default=None,
                        help="Use every chain of N random original documents (quick runs).")
    parser.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 1))
    parser.add_argument("--origins-per-chunk", type=int, default=100)
    parser.add_argument("--random-pairs-per-dataset", type=int, default=1000)
    parser.add_argument("--bertscore-per-cell", type=int, default=30,
                        help="Chains per dataset x paraphraser cell for BERTScore/ROUGE-L.")
    parser.add_argument("--bertscore-random-per-dataset", type=int, default=200)
    parser.add_argument("--dashboard-per-cell", type=int, default=3,
                        help="Human and LLM chains per dataset x paraphraser in the dashboard sample.")
    parser.add_argument("--bootstrap-samples", type=int, default=1000)
    parser.add_argument("--sbert-batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto", help="auto, cpu, mps or cuda")
    parser.add_argument("--skip-sbert", action="store_true")
    parser.add_argument("--skip-bertscore", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv=None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()

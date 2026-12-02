import pandas as pd
import pytest

from src.final_style_audit import IDS, POS_COLS, STAGES, document_metrics, validate_alignment, validate_text_chains


def sample_features():
    rows = []
    for paraphraser in ["ChatGPT", "Pegasus(full)"]:
        for i, stage in enumerate(STAGES):
            row = dict(dataset="xsum", key="sample-1", source="Human", source_group="Human",
                       paraphraser=paraphraser, group_id="xsum::sample-1", stage=stage,
                       dependency_depth=2.0 + i, type_token_ratio=.5, sentence_length_mean=4.,
                       sentence_length_variance=1., punctuation_frequency=10., average_word_length=4.)
            row.update({name: 0. for name in POS_COLS})
            row["pos_NOUN"] = 1. - i * .1
            row["pos_VERB"] = i * .1
            rows.append(row)
    return pd.DataFrame(rows)


def sample_lexical():
    return pd.DataFrame([
        dict(dataset="xsum", key="sample-1", source="Human", paraphraser=paraphraser,
             generation=stage, bleu=1. - i * .2, rougeL_f1=1. - i * .1)
        for paraphraser in ["ChatGPT", "Pegasus"] for i, stage in enumerate(STAGES)
    ])


def test_alignment_and_matched_drift():
    features = sample_features()
    assert validate_alignment(features)["complete_chains"] == 2
    details, report = document_metrics(features, sample_lexical())
    assert report["lexical_chains"] == 2
    t3 = details[details.stage.eq("t3")]
    assert t3.pos_total_variation.round(6).tolist() == [.3, .3]
    assert t3.depth_absolute_change.tolist() == [3., 3.]
    assert t3.rougeL_f1.round(6).tolist() == [.7, .7]


def test_missing_stage_or_duplicate_fails():
    frame = sample_features()
    with pytest.raises(ValueError, match="four stages"):
        validate_alignment(frame.iloc[:-1])
    with pytest.raises(ValueError, match="Duplicate"):
        validate_alignment(pd.concat([frame, frame.iloc[[0]]]))


def test_text_coverage_must_match_feature_keys():
    frame = sample_features()
    texts = frame[frame.stage.eq("t0")][list(IDS)].copy()
    for stage in STAGES:
        texts[stage] = stage + " text"
    validate_text_chains(texts, frame)
    with pytest.raises(ValueError, match="keys differ"):
        validate_text_chains(texts.iloc[:1], frame)

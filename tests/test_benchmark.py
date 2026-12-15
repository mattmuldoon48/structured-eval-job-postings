import json
from pathlib import Path

import pytest

from structured_eval.benchmark import LABELS, PREDICTIONS, RAW, SPLITS, replay, snapshot
from structured_eval.evaluate import load_jsonl
from structured_eval.holdout import conflicts, posting

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def records():
    return [load_jsonl(ROOT / path) for path in (RAW, LABELS, SPLITS, PREDICTIONS)]


def test_archived_scores_are_reproducible_without_model_calls():
    expected = json.loads(
        (ROOT / "reports/examples/v4/summary.json").read_text(encoding="utf-8")
    )
    assert snapshot(ROOT) == expected
    assert len(expected["exposed_test_ids"]) == 13
    assert expected["scores"]["test"]["examples"] == 21
    assert expected["scores"]["all"]["schema_valid"] == 63
    assert list(expected["invalid_predictions"]) == ["job-055"]


def test_replay_counts_rejected_prediction_in_denominator(records):
    scores = replay(*records)["scores"]
    for split in ["all", "dev", "test"]:
        row = scores[split]
        assert row["overall_mean_score"] == pytest.approx(
            row["valid_only_mean"] * row["schema_valid"] / row["examples"]
        )


def test_replay_joins_current_labels_by_id_instead_of_trusting_saved_answers(records):
    before = replay(*records)
    records[-1].reverse()
    assert replay(*records) == before
    row = records[1][0]
    row["security_clearance_required"] = not row["security_clearance_required"]
    assert replay(*records)["scores"]["all"] != before["scores"]["all"]


@pytest.mark.parametrize(
    "case", ["duplicate", "missing", "foreign", "split", "incomplete"]
)
def test_prediction_coverage_is_exact(records, case):
    rows = records[-1]
    if case == "duplicate":
        rows[-1] = rows[0]
    elif case == "missing":
        rows.pop()
    elif case == "foreign":
        rows[0]["id"] = "job-extra"
    elif case == "split":
        rows[0]["split"] = "other"
    elif case == "incomplete":
        del rows[0]["actual"]["company"]
    with pytest.raises(ValueError, match="prediction|split"):
        replay(*records)


def example(key, text, company=None, title=None):
    return posting({"id": key, "text": text, "company": company, "title": title})


def test_holdout_audit_catches_shared_role_and_near_duplicate_text():
    text = "Design and maintain a reliable data service supporting payment workflows for our stores"
    known = example("one", text, "Sample Corp", "Data Engineer")
    related = example("two", "New posting", "sample corp.", "Data-engineer")
    similar = example("three", text + " worldwide")
    assert conflicts([known], [related, similar]) == [
        {"id": "two", "matches": "one", "reason": "same employer and title"},
        {"id": "three", "matches": "one", "reason": "similar text"},
    ]


def test_holdout_flags_five_word_overlap_at_80_percent_but_not_below():
    text = "Design APIs and maintain reliable cloud data"
    known = example("known", text + " pipelines")
    at_cutoff = example("cutoff", text + " pipelines globally")
    below = example("below", text)

    # The candidates share 4 of 5 and 3 of 4 distinct five-word sequences, respectively.
    assert conflicts([known], [at_cutoff, below], within=False) == [
        {"id": "cutoff", "matches": "known", "reason": "similar text"}
    ]


def test_holdout_rejects_reused_id_or_text_but_unknown_employer_is_not_a_match():
    a, b = example("one", "Design software"), example("two", "Manage a team")
    assert conflicts([a], [b]) == []
    assert conflicts([a], [example("one", "Another role")])[0]["reason"] == "same ID"
    assert (
        conflicts([], [a, example("new", "Design software!")])[0]["reason"]
        == "same text"
    )

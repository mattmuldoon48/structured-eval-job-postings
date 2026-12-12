"""Offline benchmark replay against the reviewed labels in this checkout."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .dataset_checks import validate_dataset_integrity
from .evaluate import EXACT_FIELDS, LIST_FIELDS, EvalAccumulator, load_jsonl
from .holdout import conflicts, posting
from .schema import JobPostingLabel

PREDICTIONS = "reports/examples/v4/predictions.jsonl"
RAW = "data/raw/job_postings.jsonl"
LABELS = "data/labeled/labeled_jobs.jsonl"
SPLITS = "data/splits/job_splits.jsonl"
INPUTS = (
    RAW,
    LABELS,
    SPLITS,
    PREDICTIONS,
    "prompts/extract_v4.txt",
    "src/structured_eval/schema.py",
    "src/structured_eval/evaluate.py",
    "src/structured_eval/benchmark.py",
    "src/structured_eval/holdout.py",
)


def _aggregate(rows: list[tuple[JobPostingLabel, JobPostingLabel | None]]) -> dict:
    """A rejected prediction scores zero on every field, keeping the full denominator."""
    if not rows:
        raise ValueError("Empty benchmark split")
    accumulator = EvalAccumulator()
    for expected, actual in rows:
        if actual is not None:
            accumulator.add(expected, actual)
    metrics = accumulator.summary()
    valid = metrics.pop("examples")
    if valid == 0:
        raise ValueError("No schema-valid predictions in split")
    valid_mean = metrics.pop("overall_mean_score")
    weight = valid / len(rows)
    return {
        "examples": len(rows),
        "schema_valid": valid,
        "overall_mean_score": round(valid_mean * weight, 8),
        "valid_only_mean": round(valid_mean, 8),
        **{
            group: {field: round(score * weight, 8) for field, score in fields.items()}
            for group, fields in metrics.items()
        },
    }


def replay(
    raw: list[dict], labels: list[dict], splits: list[dict], predictions: list[dict]
) -> dict:
    failures = validate_dataset_integrity(raw, labels, splits)
    if failures:
        raise ValueError("; ".join(failures))
    expected = {
        row["id"]: JobPostingLabel.model_validate(
            {k: v for k, v in row.items() if k != "id"}
        )
        for row in labels
    }
    assignment = {row["id"]: row["split"] for row in splits}
    by_id = {}
    for row in predictions:
        if not isinstance(row, dict):
            raise ValueError("Expected a prediction object")
        key = row.get("id")
        if not isinstance(key, str) or key not in expected:
            raise ValueError(f"Unexpected prediction ID {key!r}")
        if key in by_id:
            raise ValueError(f"Duplicate prediction ID {key!r}")
        if row.get("split") != assignment[key]:
            raise ValueError(f"Wrong split for {key}")
        if not isinstance(row.get("in_prompt_comparison"), bool):
            raise ValueError(f"Missing exposure flag for {key}")
        actual = row.get("actual")
        if not isinstance(actual, dict) or set(actual) != set(
            EXACT_FIELDS + LIST_FIELDS
        ):
            raise ValueError(f"Wrong prediction fields for {key}")
        by_id[key] = row
    missing = sorted(expected.keys() - by_id.keys())
    if missing:
        raise ValueError(f"Missing predictions for {', '.join(missing)}")

    catalog = {
        row["id"]: posting(
            {
                **row,
                "company": expected[row["id"]].company,
                "title": expected[row["id"]].title,
            }
        )
        for row in raw
    }
    dev = [catalog[k] for k in sorted(catalog) if assignment[k] == "dev"]
    test = [catalog[k] for k in sorted(catalog) if assignment[k] == "test"]
    rejected = {}
    exposed = []
    groups: dict[str, list[tuple[JobPostingLabel, JobPostingLabel | None]]] = (
        defaultdict(list)
    )
    for key in sorted(expected):
        row = by_id[key]
        if row["in_prompt_comparison"]:
            exposed.append(key)
        try:
            actual_label = JobPostingLabel.model_validate(row["actual"])
        except ValidationError as error:
            rejected[key] = [e["msg"] for e in error.errors(include_input=False)]
            actual_label = None
        pair = (expected[key], actual_label)
        groups["all"].append(pair)
        groups[assignment[key]].append(pair)
    return {
        "invalid_predictions": rejected,
        "cross_split_matches": conflicts(dev, test, within=False),
        "prompt_comparison_size": len(exposed),
        "exposed_test_ids": [key for key in exposed if assignment[key] == "test"],
        "scores": {name: _aggregate(groups[name]) for name in ("all", "dev", "test")},
    }


def snapshot(root: Path) -> dict[str, Any]:
    return {
        "model": "gpt-4.1-mini",
        "extracted": "2026-05-24",
        "prompt": "extract_v4.txt",
        "sha256": {
            name: sha256((root / name).read_text(encoding="utf-8").encode()).hexdigest()
            for name in INPUTS
        },
        **replay(
            *(load_jsonl(root / path) for path in (RAW, LABELS, SPLITS, PREDICTIONS))
        ),
    }

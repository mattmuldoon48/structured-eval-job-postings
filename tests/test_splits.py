import sys
from pathlib import Path

import pytest

from scripts import create_splits
from structured_eval.splits import assign_split, build_split_records, load_split_map, normalized_ratios


@pytest.mark.parametrize("alias", ["direct", "nested", "symlink", "hardlink"])
def test_create_splits_refuses_to_overwrite_raw_postings(tmp_path: Path, monkeypatch, capsys, alias):
    raw = tmp_path / "raw.jsonl"
    original = b'{"id":"job-001","text":"Keep this posting"}\n'
    raw.write_bytes(original)
    output = tmp_path / "splits.jsonl"
    if alias == "direct":
        output = raw
    elif alias == "nested":
        output = tmp_path / "new" / ".." / raw.name
    elif alias == "symlink":
        output.symlink_to(raw)
    else:
        output.hardlink_to(raw)

    monkeypatch.setattr(create_splits, "RAW_PATH", raw)
    monkeypatch.setattr(sys, "argv", ["create_splits.py", "--output", str(output)])
    with pytest.raises(SystemExit) as exc:
        create_splits.run()

    assert exc.value.code == 2
    assert "--output must differ from the raw postings file" in capsys.readouterr().err
    assert raw.read_bytes() == original


def test_assign_split_is_deterministic():
    assert assign_split("job-001") == assign_split("job-001")


def test_normalized_ratios_sum_to_one():
    ratios = normalized_ratios({"dev": 7, "test": 3})

    assert ratios["dev"] == 0.7
    assert ratios["test"] == 0.3


@pytest.mark.parametrize("invalid_ratio", [-0.1, float("inf"), float("nan")])
def test_normalized_ratios_reject_invalid_values(invalid_ratio):
    with pytest.raises(ValueError, match="Split ratios must be finite and non-negative"):
        normalized_ratios({"dev": 1.0, "test": invalid_ratio})


def test_build_split_records_includes_ids_and_splits():
    records = build_split_records([{"id": "job-001"}, {"id": "job-002"}])

    assert records[0]["id"] == "job-001"
    assert records[0]["split"] in {"dev", "test"}


def test_load_split_map(tmp_path: Path):
    path = tmp_path / "splits.jsonl"
    path.write_text('{"id": "job-001", "split": "dev"}\n', encoding="utf-8")

    assert load_split_map(path) == {"job-001": "dev"}


def test_load_split_map_rejects_duplicate_ids(tmp_path: Path):
    path = tmp_path / "splits.jsonl"
    path.write_text(
        '{"id": "job-001", "split": "dev"}\n'
        '{"id": "job-001", "split": "test"}\n',
        encoding="utf-8",
    )

    with pytest.raises(
        ValueError,
        match="Duplicate split ID 'job-001' on line 2; first seen on line 1",
    ):
        load_split_map(path)

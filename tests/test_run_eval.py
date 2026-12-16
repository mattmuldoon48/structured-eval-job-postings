import json
import sys
from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts import run_eval
from structured_eval.evaluate import score_prediction_records
from structured_eval.llm_client import LLMResult


class FrozenClock:
    @staticmethod
    def now():
        return datetime(2026, 10, 14, 12, 0, 0)


def test_same_second_replays_preserve_separate_run_artifacts(tmp_path, monkeypatch):
    reports = tmp_path / "runs"
    predictions = Path(__file__).parent / "fixtures" / "replay_predictions.jsonl"
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(run_eval, "datetime", FrozenClock)

    for limit in (1, 2):
        monkeypatch.setattr(
            sys,
            "argv",
            ["run_eval.py", "--replay-predictions", str(predictions), "--limit", str(limit)],
        )
        run_eval.run()
        if limit == 1:
            first_dir = next(reports.iterdir())
            original_files = {path.name: path.read_bytes() for path in first_dir.iterdir()}

    assert {path.name: path.read_bytes() for path in first_dir.iterdir()} == original_files
    second_dir, = set(reports.iterdir()) - {first_dir}
    assert json.loads(original_files["summary.json"])["examples"] == 1
    assert json.loads((second_dir / "summary.json").read_text(encoding="utf-8"))["examples"] == 2


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--min-overall", "1.1"),
        ("--min-overall", "nan"),
        ("--min-metric", "exact_accuracy.remote_policy=-1"),
        ("--min-metric", "exact_accuracy.remote_polic=0.8"),
        ("--min-metric", "normalized_text_score.salary_min=0.8"),
        ("--min-metric", "overall_mean_score.foo=0.8"),
        ("--min-metric", "missing-threshold"),
    ],
)
def test_invalid_gates_stop_before_live_evaluation(tmp_path, monkeypatch, capsys, option, value):
    reports = tmp_path / "runs"
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(run_eval, "run_live_eval", lambda *args: pytest.fail("live evaluation started"))
    monkeypatch.setattr(sys, "argv", ["run_eval.py", option, value])

    with pytest.raises(SystemExit) as error:
        run_eval.run()

    assert error.value.code == 2
    assert option in capsys.readouterr().err
    assert not reports.exists()


@pytest.mark.parametrize(
    ("gate_args", "expected_status"),
    [
        pytest.param([], None, id="ungated"),
        pytest.param(["--min-overall", "0"], "passed", id="zero-overall"),
        pytest.param(
            ["--min-metric", "exact_accuracy.remote_policy=0"],
            "passed",
            id="metric-only",
        ),
        pytest.param(["--min-overall", "1"], "failed", id="failing-overall"),
    ],
)
def test_replay_reports_only_configured_quality_gate_outcomes(
    tmp_path, monkeypatch, gate_args, expected_status
):
    fixture = Path(__file__).parent / "fixtures" / "replay_predictions.jsonl"
    records = [json.loads(line) for line in fixture.read_text(encoding="utf-8").splitlines()]
    records[0]["actual"]["title"] = "Unrelated role"
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )
    reports = tmp_path / "runs"
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(
        sys,
        "argv",
        ["run_eval.py", "--replay-predictions", str(predictions), *gate_args],
    )

    if expected_status == "failed":
        with pytest.raises(SystemExit) as error:
            run_eval.run()
        assert error.value.code == 1
    else:
        run_eval.run()

    run_dir, = reports.iterdir()
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    if expected_status is None:
        assert "## Quality Gates" not in report
    else:
        assert f"- Status: `{expected_status}`" in report


@pytest.mark.parametrize(
    "extra_fields",
    [{}, {"employment_typ": "full_time"}],
    ids=["record-metadata", "unknown-label-field"],
)
def test_saved_labels_reach_scoring_without_relaxing_schema(
    tmp_path, monkeypatch, extra_fields
):
    raw_path = tmp_path / "raw.jsonl"
    labels_path = tmp_path / "labels.jsonl"
    raw_path.write_text(
        json.dumps({"id": "job-test", "text": "Acme hybrid role"}) + "\n",
        encoding="utf-8",
    )
    labels_path.write_text(
        json.dumps({
            "id": "job-test", "company": "Acme", "remote_policy": "hybrid", **extra_fields
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(run_eval, "RAW_PATH", raw_path)
    monkeypatch.setattr(run_eval, "LABELED_PATH", labels_path)
    record, = run_eval.build_joined_records()
    predictions = [{**record, "actual": {"company": "Acme", "remote_policy": "remote"}}]

    if extra_fields:
        with pytest.raises(ValidationError) as error:
            score_prediction_records(predictions)
        assert [(item["loc"], item["type"]) for item in error.value.errors()] == [
            (("employment_typ",), "extra_forbidden")
        ]
    else:
        summary, mismatches, _ = score_prediction_records(predictions)
        assert summary["examples"] == 1
        assert summary["exact_accuracy"]["company"] == 1.0
        assert summary["exact_accuracy"]["remote_policy"] == 0.0
        assert [
            (item["id"], item["field"], item["expected"], item["actual"])
            for item in mismatches
        ] == [("job-test", "remote_policy", "hybrid", "remote")]


@pytest.mark.parametrize("empty_file", [False, True], ids=["unmatched-split", "empty-file"])
def test_replay_rejects_empty_selections_without_reports(tmp_path, monkeypatch, empty_file):
    reports = tmp_path / "runs"
    predictions = Path(__file__).parent / "fixtures" / "replay_predictions.jsonl"
    flags = ["--split", "missing-split"]
    if empty_file:
        predictions = tmp_path / "empty.jsonl"
        predictions.write_text(" \n\t\n", encoding="utf-8")
        flags = []
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(
        sys, "argv", ["run_eval.py", "--replay-predictions", str(predictions), *flags]
    )

    with pytest.raises(ValueError):
        run_eval.run()

    assert not any(path.is_file() for path in reports.rglob("*"))


def test_live_eval_rejects_empty_selection_before_model_setup(tmp_path, monkeypatch):
    def fail_if_called():
        raise AssertionError("Empty evaluations must not initialize the model client")

    raw = tmp_path / "raw.jsonl"
    labels = tmp_path / "labels.jsonl"
    raw.write_text("", encoding="utf-8")
    labels.write_text("", encoding="utf-8")
    reports = tmp_path / "runs"
    monkeypatch.setattr(run_eval, "RAW_PATH", raw)
    monkeypatch.setattr(run_eval, "LABELED_PATH", labels)
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(run_eval.LLMClient, "from_env", fail_if_called)
    monkeypatch.setattr(sys, "argv", ["run_eval.py"])

    with pytest.raises(ValueError):
        run_eval.run()

    assert not any(path.is_file() for path in reports.rglob("*"))


def test_live_eval_preserves_completed_results_and_exits_on_extraction_failure(
    tmp_path, monkeypatch
):
    raw = tmp_path / "raw.jsonl"
    labels = tmp_path / "labels.jsonl"
    reports = tmp_path / "runs"
    expected = {"company": "Acme", "remote_policy": "hybrid"}
    ids = ["completed", "failed", "unattempted"]
    raw.write_text(
        "".join(json.dumps({"id": job_id, "text": "Acme hybrid role"}) + "\n" for job_id in ids),
        encoding="utf-8",
    )
    labels.write_text(
        "".join(json.dumps({"id": job_id, **expected}) + "\n" for job_id in ids),
        encoding="utf-8",
    )

    class OfflineClient:
        model = "offline-test"
        calls = 0

        def generate_with_usage(self, messages):
            self.calls += 1
            assert self.calls <= 2, "Evaluation must stop after invalid extraction"
            response = expected if self.calls == 1 else {**expected, "remote_policy": "sometimes"}
            return LLMResult(content=json.dumps(response), latency_seconds=0.1)

    client = OfflineClient()
    monkeypatch.setattr(run_eval, "RAW_PATH", raw)
    monkeypatch.setattr(run_eval, "LABELED_PATH", labels)
    monkeypatch.setattr(run_eval, "REPORTS_DIR", reports)
    monkeypatch.setattr(run_eval.LLMClient, "from_env", lambda: client)
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--min-overall", "1"])

    with pytest.raises(SystemExit) as error:
        run_eval.run()

    assert error.value.code == 1
    assert client.calls == 2
    run_dir, = reports.iterdir()
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["requested_examples"] == 3
    assert summary["examples"] == 1
    assert summary["failed_examples"] == 1
    assert summary["overall_mean_score"] == 1.0
    assert summary["quality_gate_failures"] == []
    predictions = [
        json.loads(line)
        for line in (run_dir / "predictions.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["id"] for record in predictions] == ["completed"]
    assert predictions[0]["actual"] == predictions[0]["expected"]
    errors = [
        json.loads(line)
        for line in (run_dir / "errors.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [(record["id"], record["error_type"]) for record in errors] == [
        ("failed", "ValidationError")
    ]

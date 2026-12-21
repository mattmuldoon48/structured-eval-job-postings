from rich.console import Console

from scripts import analyze_run
from structured_eval.schema import JobPostingLabel


def test_collect_mismatches_groups_by_field():
    expected = JobPostingLabel(
        company="Acme Corp",
        title="Senior AI Engineer",
        location="Philadelphia",
        remote_policy="hybrid",
        required_skills=["Python", "RAG"],
    )
    actual = JobPostingLabel(
        company="Acme",
        title="Senior AI Engineer",
        location="Remote",
        remote_policy="remote",
        required_skills=["Java"],
    )

    grouped = analyze_run.collect_mismatches(
        [
            {
                "id": "job-001",
                "expected": expected.model_dump(mode="json"),
                "actual": actual.model_dump(mode="json"),
            }
        ]
    )

    assert "company" in grouped
    assert "location" in grouped
    assert "remote_policy" in grouped
    assert "required_skills" in grouped
    assert grouped["remote_policy"][0]["id"] == "job-001"


def test_mismatch_examples_preserve_literal_prediction_text(monkeypatch, capsys):
    monkeypatch.setattr(analyze_run, "console", Console(width=160, color_system=None))
    mismatch = {
        "id": "job-[draft]",
        "metric": "normalized_text_score",
        "score": 0.0,
        "expected": "[remote] developer",
        "actual": "ML [/team] :rocket:",
    }

    analyze_run.render_mismatch_summary({"title": [mismatch]}, examples_per_field=1)

    output = capsys.readouterr().out
    assert "job-[draft]" in output
    assert "expected='[remote] developer'" in output
    assert "actual='ML [/team] :rocket:'" in output

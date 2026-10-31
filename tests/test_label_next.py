import pytest

from scripts.label_next import prompt_edit_field


@pytest.mark.parametrize(
    ("field", "current_value"),
    [
        ("company", "Incorrect company"),
        ("salary_min", 120000),
        ("required_years_experience", 5.0),
    ],
)
def test_null_edit_clears_nullable_values(monkeypatch, field, current_value):
    monkeypatch.setattr("builtins.input", lambda _prompt: " NuLl ")

    assert prompt_edit_field(field, current_value) is None


def test_blank_edit_keeps_existing_value(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _prompt: "  ")

    assert prompt_edit_field("salary_min", 120000) == 120000

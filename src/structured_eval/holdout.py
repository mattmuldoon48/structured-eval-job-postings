"""Find possible duplicate postings before freezing a small evaluation split."""

from dataclasses import dataclass
import re


@dataclass(frozen=True)
class Posting:
    id: str
    role: tuple[str, str]
    text: tuple[str, ...]
    shingles: frozenset[tuple[str, ...]]


def _words(value: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+(?:\+\+|#)?", value.casefold()))


def posting(row: dict) -> Posting:
    if not isinstance(row, dict):
        raise ValueError("Expected a posting object")
    for field in ("id", "text"):
        if not isinstance(row.get(field), str) or not row[field].strip():
            raise ValueError(f"Missing or blank {field}")
    role = []
    for field in ("company", "title"):
        value = row[field]
        if value is not None and not isinstance(value, str):
            raise ValueError(f"Invalid {field} for {row['id']}")
        role.append(" ".join(_words(value or "")))
    words = _words(row["text"])
    if not words:
        raise ValueError(f"No words in {row['id']}")
    shingles = frozenset(words[i : i + 5] for i in range(len(words) - 4))
    return Posting(row["id"].strip(), (role[0], role[1]), words, shingles)


def overlap(left: Posting, right: Posting) -> str | None:
    if left.id == right.id:
        return "same ID"
    if left.text == right.text:
        return "same text"
    if all(left.role) and left.role == right.role:
        return "same employer and title"
    union = left.shingles | right.shingles
    if union and len(left.shingles & right.shingles) / len(union) >= 0.8:
        return "similar text"
    return None


def conflicts(
    prior: list[Posting], candidates: list[Posting], *, within: bool = True
) -> list[dict]:
    """Flag collisions with known data and, optionally, within the proposed holdout."""
    reference = prior.copy()
    results = []
    for candidate in candidates:
        for other in reference:
            reason = overlap(other, candidate)
            if reason:
                results.append(
                    {"id": candidate.id, "matches": other.id, "reason": reason}
                )
        if within:
            reference.append(candidate)
    return results

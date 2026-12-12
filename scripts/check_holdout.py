"""Audit candidate records separately from the fixed historical benchmark."""

import argparse
from pathlib import Path

from structured_eval.benchmark import LABELS, RAW
from structured_eval.evaluate import load_jsonl
from structured_eval.holdout import conflicts, posting

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "candidates", type=Path, help="JSONL with id, text, company and title"
    )
    args = parser.parse_args()
    labels = {row["id"]: row for row in load_jsonl(ROOT / LABELS)}
    known = [posting({**row, **labels[row["id"]]}) for row in load_jsonl(ROOT / RAW)]
    try:
        proposed = [posting(row) for row in load_jsonl(args.candidates)]
    except (ValueError, KeyError, OSError) as error:
        raise SystemExit(f"Invalid holdout input: {error}") from error
    if not proposed:
        raise SystemExit("No proposed holdout records")
    issues = conflicts(known, proposed)
    for issue in issues:
        print(f"{issue['id']} matches {issue['matches']} ({issue['reason']})")
    if issues:
        raise SystemExit(
            f"Review {len(issues)} possible overlaps before freezing this split"
        )
    print(
        f"No matches among {len(proposed)} candidates or against {len(known)} existing records"
    )


if __name__ == "__main__":
    main()

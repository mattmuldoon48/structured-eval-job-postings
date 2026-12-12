"""Check the complete saved benchmark without importing a model client."""

import argparse
import json
from pathlib import Path

from structured_eval.benchmark import snapshot

ROOT = Path(__file__).resolve().parents[1]
SUMMARY = ROOT / "reports/examples/v4/summary.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write",
        action="store_true",
        help="Replace the expected snapshot after reviewing the change. CI never does this.",
    )
    args = parser.parse_args()
    try:
        result = snapshot(ROOT)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Replay failed: {exc}") from exc
    for split, values in result["scores"].items():
        print(
            f"{split:4}  {values['schema_valid']}/{values['examples']} schema-valid  "
            f"score {values['overall_mean_score']:.6f}"
        )
    print("Invalid predictions:", sorted(result["invalid_predictions"]))
    print(
        "Test examples used during prompt comparison:", len(result["exposed_test_ids"])
    )
    if args.write:
        SUMMARY.write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return
    expected = json.loads(SUMMARY.read_text(encoding="utf-8"))
    if expected != result:
        keys = sorted(
            k
            for k in expected.keys() | result.keys()
            if expected.get(k) != result.get(k)
        )
        raise SystemExit(
            "Snapshot drift in " + ", ".join(keys) + ". Review before using --write."
        )


if __name__ == "__main__":
    main()

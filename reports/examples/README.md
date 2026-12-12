# Offline benchmark replay

Run `make replay-benchmark` from the repository root after installation. It uses the checked-in data and makes no model requests.

- [Predictions](v4/predictions.jsonl) contain the scored fields from the May 24, 2026 dev and test runs, their IDs, split and prior prompt-comparison membership. The model was `gpt-4.1-mini` and the recorded prompt name was `extract_v4.txt`. Free-text notes, duplicate expected labels, request metadata and raw prompts are excluded.
- [Summary](v4/summary.json) records the scores, rejected IDs, split overlap and SHA-256 fingerprints of the replay inputs. The prompt hash describes the checked-in prompt at replay time. Historical runs recorded its filename only.
- [Benchmark notes](../../docs/benchmark_snapshot.md) explain how the current schema and scorer affect the result.

The full replay checks each prediction against the reviewed label for the same ID. It rejects missing IDs, duplicates, unexpected IDs, wrong splits and incomplete field sets. The original invalid output for `job-055` remains visible and scores zero. Any difference from the expected validation failures or scores causes CI to fail.

To review a deliberate change, run `python scripts/replay_benchmark.py` first. Inspect the predictions, labels and scorer, then run `python scripts/replay_benchmark.py --write` and review the diff. Keep a separate snapshot for a new model run. Never copy the full contents of an ignored run directory into source control.

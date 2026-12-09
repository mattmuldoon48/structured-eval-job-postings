# structured-eval-job-postings

[![CI](https://github.com/mattmuldoon48/structured-eval-job-postings/actions/workflows/ci.yml/badge.svg)](https://github.com/mattmuldoon48/structured-eval-job-postings/actions/workflows/ci.yml)

A production-style Python LLM evaluation harness for structured extraction from job postings. It combines human-reviewed labels, Pydantic schema validation, prompt versioning, deterministic dev/test splits, and benchmark reports for measuring structured-output quality over time.

Current benchmark: `gpt-4.1-mini` with `extract_v4.txt` scores `0.920` overall on 64 reviewed job postings, with a `0.906` held-out test score.

## Why this exists

This project demonstrates applied LLM engineering for AI roles by focusing on:
- structured output design with Pydantic schemas
- annotation workflow for clean ground truth
- validation and regression testing
- direct SDK usage without a large framework
- clear, professional project structure

## Workflow

```text
raw job postings
  -> LLM draft labels
  -> human review
  -> validated JSONL ground truth
  -> prompt eval runs
  -> dev/test benchmark comparison
```

The goal is not just to call an LLM. The goal is to build a small, inspectable evaluation loop that can tell whether prompt changes improve extraction quality without silently breaking fields like seniority, remote policy, salary, or skill lists.

## Results

Latest eval snapshot using `gpt-4.1-mini` and `extract_v4.txt` on 64 examples:

| Metric | Score |
| --- | ---: |
| Overall mean score | 0.920 |
| Company exact accuracy | 0.984 |
| Title exact accuracy | 0.938 |
| Seniority exact accuracy | 0.938 |
| Employment type exact accuracy | 0.969 |
| Remote policy exact accuracy | 0.766 |
| Salary min/max exact accuracy | 0.984 / 1.000 |
| Required years exact accuracy | 0.953 |
| Company normalized text score | 0.997 |
| Title normalized text score | 0.983 |
| Location normalized text score | 0.913 |
| Required skills soft F1 | 0.792 |
| Nice-to-have skills soft F1 | 0.680 |

Latest dev/test benchmark:

| Split | Examples | Overall | Required skills soft F1 | Nice-to-have skills soft F1 | Seniority accuracy |
| --- | ---: | ---: | ---: | ---: | ---: |
| dev | 43 | 0.927 | 0.826 | 0.739 | 0.930 |
| test | 21 | 0.906 | 0.722 | 0.560 | 0.952 |

See [docs/project_summary.md](docs/project_summary.md) for a reviewer-friendly overview and [docs/benchmark_snapshot.md](docs/benchmark_snapshot.md) for the current benchmark summary and error analysis.

## Known limitations and next improvements

- Remote policy is the weakest high-level field because job postings often mix remote, hybrid, onsite, and location-eligibility language.
- Location extraction still has edge cases around multi-location roles, remote roles with state restrictions, and recruiter-provided locations that conflict with the body text.
- Required vs nice-to-have skills are difficult to separate when postings list tools, responsibilities, and preferences in the same paragraph.
- The dataset is intentionally small and inspectable; adding 20-40 more diverse postings would make the held-out benchmark more representative.
- The next prompt pass should focus on remote policy rules, location normalization, and cleaner skill-list boundaries.

## Setup

Python **3.10 or newer** is required. These examples use `python3.11`; if you choose another installed interpreter, check that it meets the requirement before creating the environment. Run setup from the repository root.

1. Create a virtual environment

```bash
python3.11 --version
python3.11 -m venv .venv
source .venv/bin/activate
```

2. Install dependencies

```bash
python -m pip install -e .
```

3. For LLM-assisted labeling, live evaluation, or benchmarks, copy the example environment file. Manual labeling, local checks, and batch previews need neither `.env` nor an API key after dependency installation.

```bash
cp .env.example .env
```

4. For those live commands, set your OpenAI credentials in `.env`

```env
OPENAI_API_KEY=sk-...
OPENAI_MODEL=gpt-4.1-mini
```

## Quick commands

Run the local non-API checks:

```bash
make ci
```

Run the standard live dev/test benchmark:

```bash
make benchmark
```

LLM-assisted labeling and live eval commands require an OpenAI API key. CI uses replay-mode scoring where possible so the public checks do not require API credentials or spend tokens.

Workload limits must be positive integers: use `--limit` for batch labeling, draft review, and live/replay evaluation, or `--limit-per-split` for benchmarking. Omitting the option processes all eligible records in the selected scope. Zero and negative values exit with usage status `2` before processing starts; zero is not a dry-run mode. Use `label_batch.py --dry-run` to preview labeling, or replay saved predictions for local scoring without model calls.

## Data layout

- `data/raw/job_postings.jsonl` — raw job posting inputs
- `data/labeled/labeled_jobs.jsonl` — accepted labels
- `data/splits/job_splits.jsonl` — deterministic dev/test split assignments
- `prompts/extract_v1.txt` — baseline extraction prompt template
- `prompts/extract_v2.txt` — conservative extraction prompt template
- `prompts/extract_v3.txt` — prompt with explicit seniority rules
- `prompts/extract_v4.txt` — default prompt with refined skill-list rules

Current dataset:

- 64 raw job postings
- 64 validated reviewed labels
- deterministic split: 43 dev examples, 21 test examples
- AI/ML, LLM, agentic AI, MLOps, and full-stack AI engineering roles

Example structured label:

```json
{
  "id": "job-001",
  "company": "example company",
  "title": "machine learning engineer",
  "seniority": "senior",
  "employment_type": "full_time",
  "location": "Philadelphia, PA",
  "remote_policy": "hybrid",
  "salary_min": 120000,
  "salary_max": 160000,
  "required_years_experience": 5,
  "required_skills": ["Python", "AWS", "LLMs", "MLOps"],
  "nice_to_have_skills": ["LangGraph", "RAG", "Kubernetes"],
  "security_clearance_required": false,
  "sponsorship_available": false,
  "labeling_notes": null
}
```

`id` belongs to the saved dataset record, not the `JobPostingLabel` schema. Live evaluation separates that identifier from the ground-truth label before validation. In saved `predictions.jsonl` records, keep `id` on the outer record; nested `expected` and `actual` objects contain label fields only. Other unknown label fields are still rejected.

## Labeling workflow

1. Add raw job postings to `data/raw/job_postings.jsonl` as JSONL records with `id` and `text`.
2. Run `python scripts/label_next.py`.
3. Review the LLM draft label, accept it, or edit fields.
4. Approved labels are appended to `data/labeled/labeled_jobs.jsonl`.

The source preview shows at most the first 800 characters in `label_next.py` and 1,200 in `review_drafts.py`, followed by `...` when truncated. These are display limits; draft generation receives the full posting. Before approving or manually labeling a truncated posting, inspect its complete source from the repository root (replace `job-003` with the displayed ID):

```bash
python - job-003 <<'PY'
import json
import sys
from pathlib import Path

with Path("data/raw/job_postings.jsonl").open(encoding="utf-8") as stream:
    records = (json.loads(line) for line in stream if line.strip())
    record = next(row for row in records if row["id"] == sys.argv[1])
print(record["text"])
PY
```

To label manually without model calls, clear the key for this command:

```bash
OPENAI_API_KEY= python scripts/label_next.py
```

The empty process-environment value takes precedence over a key in `.env`. The command opens the field editor with schema defaults instead of an LLM draft, validates your entries, and appends the label to the same labeled-data file.

When editing in `label_next.py`, press Enter to keep the current value or type `null` (case-insensitive) to clear a nullable field, such as an unstated salary, years of experience, location, or notes. The edited record is schema-validated before it is appended.

In both `label_next.py` and `review_drafts.py`, enter `required_skills` and `nice_to_have_skills` as comma-separated names, such as `Python, SQL`, without JSON brackets or quotes. Enter a single comma (`,`) to clear a skill list; pressing Enter keeps its current contents. Do not enter `[]`: the editor treats it as a literal skill. Skill lists are not nullable, so `null` is not a way to clear them.

To enter multiline raw postings interactively without model calls:

```bash
python scripts/ingest_jobs.py
```

Finish each posting with `###END###` on its own line. The command appends a new `job-NNN` ID above the highest existing job number, even when the raw records have been reordered; it does not renumber existing records or create labels.

For larger batches, preview up to five pending jobs without calling the model or writing labels:

```bash
python scripts/label_batch.py --dry-run --limit 5
```

The preview lists raw IDs absent from the labeled file, in raw-file order. Previously generated drafts already count as labeled and are skipped.

Remove `--dry-run` to call the model and append draft labels for that selection:

```bash
python scripts/label_batch.py --limit 5
```

Omit `--limit` to process all currently unlabeled raw jobs. Treat batch labels as draft ground truth until reviewed.

Use `labeling_notes` for ambiguous human decisions that should be visible during later prompt or policy reviews; leave it null when the label is straightforward.

Review draft labels one at a time. The review queue includes labels whose `labeling_notes` contains `needs human review`, regardless of capitalization:

```bash
python scripts/review_drafts.py
```

Accepting a draft validates it against `JobPostingLabel` before saving and sets the entire `labeling_notes` field to `null`, not just the review marker. Use Edit instead if you need to retain a human rationale: replace the notes with your reviewed explanation and remove `needs human review`. Keeping that phrase leaves the edited record in the review queue on the next invocation.

In Edit, an empty response keeps the current field value; enter the literal `null` to clear nullable notes. For skill lists, use the comma-separated entry and clearing syntax described above. Each successful Accept or Edit saves immediately. Skip and Quit do not save the current draft, but do not undo earlier saves. If validation fails, the command stops and leaves that draft unchanged on disk; correct it before reviewing it again.

## Validation

Run label validation for all labeled examples:

```bash
python scripts/validate_labels.py
```

Run the individual tests and data checks:

```bash
python -m pytest -q
python scripts/validate_labels.py
python scripts/check_dataset.py
```

Each split record must use the string `"dev"` or `"test"` for `split`. The dataset checker reports invalid split values—including JSON arrays or objects—alongside ID-alignment and draft-label failures, then exits with status `1`; it does not coerce malformed split values into an assignment.

Run all non-API CI checks, including the fixture replay quality gate:

```bash
make ci
```

GitHub Actions runs the same `make ci` target on pushes and pull requests. After tests and data checks pass, it replays saved fixture predictions with overall, seniority, and required-skill quality gates; no API credentials are needed. The replay writes ignored artifacts under `reports/runs/`. The three individual commands above omit this replay gate.

## Evaluation

Run the extraction eval against the labeled dataset with the default prompt, `extract_v4.txt`:

```bash
python scripts/run_eval.py
```

Select a prompt for `run_eval.py` or `run_benchmark.py` using a path relative to the repository's `prompts/` directory (for example, `extract_v2.txt`, not `prompts/extract_v2.txt`), or an absolute path to a custom prompt:

```bash
python scripts/run_eval.py --prompt extract_v2.txt
```

Run a split-specific eval:

```bash
python scripts/create_splits.py
python scripts/run_eval.py --split dev
python scripts/run_eval.py --split test
```

`create_splits.py` regenerates assignments for all raw job IDs and replaces `data/splits/job_splits.jsonl` by default. Rerun it after adding raw postings. With the same seed, existing IDs keep their assignments; adding jobs does not rebalance them to exact dev/test counts.

Preview assignments in a separate file before changing the benchmark split:

```bash
python scripts/create_splits.py --output /tmp/job_splits_preview.jsonl
```

Add `--seed YOUR_SEED` to preview a different assignment, but keep the established seed when extending a benchmark you want to compare over time. `--output` changes only where the generator writes: live split evals and `check_dataset.py` still read `data/splits/job_splits.jsonl`, not the preview. The preview path is also replaced on each invocation.

Run the standard dev/test benchmark and compare the splits:

```bash
python scripts/run_benchmark.py --prompt extract_v4.txt
```

The benchmark runs dev first, then test, using the same prompt, per-split limit, and configured quality gates. It stops on the first nonzero eval exit: a dev failure prevents the test run, and a failure in either split prevents the final comparison table. A missing comparison therefore does not mean both splits completed. Check the failing eval's output and any run artifacts it wrote before rerunning; use separate `run_eval.py --split dev` and `--split test` commands if you need to inspect both splits despite a failure.

Each child evaluation hands its exact summary path back to the benchmark through a private temporary file. The comparison does not select the newest report in `reports/runs/`, so another evaluation finishing in the same checkout cannot replace either selected split's output.

Run with quality gates:

```bash
python scripts/run_eval.py \
  --min-overall 0.85 \
  --min-metric exact_accuracy.remote_policy=0.80 \
  --min-metric soft_list_f1.required_skills=0.60
```

`--min-overall` and each repeatable `--min-metric metric_group.field=value` set inclusive minimum scores: equality passes, and every configured gate must pass. Thresholds must be between `0` and `1`, inclusive; metric targets must name a field in the corresponding summary metric group. If a valid gate is not met, the runner writes its normal run artifacts and exits with status `1`; inspect `quality_gate_failures` in `summary.json` for the reasons.

Without either gate option, the run is ungated: `report.md` omits the Quality Gates section and makes no passing-gate claim. An empty `quality_gate_failures` list alone does not establish that any acceptance threshold was checked; inspect `quality_gates` as well. An explicit threshold of `0` still configures a gate.

Gate configuration is checked after generation/scoring, not before live model calls. Malformed metric expressions, out-of-range thresholds, and unknown metric targets raise an error before the normal prediction and report files are written. Check new gate settings locally first by using the same options with the replay fixture:

```bash
python scripts/run_eval.py \
  --replay-predictions tests/fixtures/replay_predictions.jsonl \
  --min-overall 0.85 \
  --min-metric exact_accuracy.remote_policy=0.80 \
  --min-metric soft_list_f1.required_skills=0.60
```

This preflight needs no API key or model calls, but writes a new run directory under `reports/runs/`. It checks gate configuration against fixture scores, not the quality of your current prompt or model.

Estimate run cost from token usage by passing current model rates:

```bash
python scripts/run_eval.py \
  --input-cost-per-1m 0.40 \
  --output-cost-per-1m 1.60
```

Cost estimates are advisory run metadata only: they depend on the rates passed at run time and do not change scoring, quality gates, or saved labels.

Both pricing flags are required; omitting either leaves `cost_estimate` as `null`. Prices are explicit inputs, not fetched model rates. In replay mode, token usage and request latency come from the selected predictions' saved `usage` records. Supplying rates reprices those saved tokens; nonzero replay cost or latency does not represent new API spend or time spent running the local replay.

Usage covers retained telemetry, not necessarily every scored or attempted example. Missing or null counters contribute zero, and a live extraction that fails parsing or schema validation is excluded even if the model already returned a response. `usage.examples` counts retained usage records, and average request latency uses that count as its denominator. Zero or incomplete reported usage is therefore not proof of zero spend; use provider billing records for reconciliation.

Replay an existing prediction file without making model calls. In the commands below, replace the quoted run-ID placeholders with your saved run IDs and keep the quotes:

```bash
python scripts/run_eval.py \
  --replay-predictions "reports/runs/<run-id>/predictions.jsonl"
```

Replay mode is the safest default when reviewing scoring changes: it validates and re-scores the saved `expected` and `actual` labels locally without making model calls. It does not reload ground truth from `data/labeled/labeled_jobs.jsonl`, so label corrections made after the original run are not reflected in replay scores. Use a live eval to measure prompt or model-output changes.

Likewise, `--split` filters the saved records' `split` field rather than consulting current split assignments. A full-dataset live run saves `split: null`; replay that file without `--split`, or use predictions from a split-specific run.

Both live and replay evaluation require at least one selected example. An empty/whitespace-only prediction file or a split filter that matches no records fails with a nonzero exit before model setup, scoring, or report-file writes. The runner may leave an empty run directory; its existence is not evidence that an evaluation completed.

Replay does not carry over the source run's failure or completeness metadata: it reads only the selected prediction records, sets `requested_examples` to their count, and sets `failed_examples` to `0`. If a live run stopped early, replay can pass every quality gate on its successfully saved subset. Before treating a replay as a full-dataset result, check the original run's `summary.json` and any `errors.jsonl` against the intended example count. Replay success does not establish that the original extraction completed.

Replay report metadata describes the scoring run, not the original extraction configuration: `model` is `"replay"`, `prompt` is `"replay:<prediction-file-path>"`, and `replay_source_path` records the input prediction path. Passing `--prompt` during replay has no effect. Keep the original live run's `summary.json` alongside its predictions to retain the recorded generating model and prompt path; replay does not recover them.

Compare two eval runs:

```bash
python scripts/compare_runs.py \
  "reports/runs/<baseline-run-id>/summary.json" \
  "reports/runs/<candidate-run-id>/summary.json"
```

The comparison is descriptive, not a regression gate: every delta is candidate minus baseline. Positive score deltas indicate higher scores, but positive token, latency, or cost deltas indicate more resource use. Rows are sorted by absolute delta; because their units differ, the first row is not necessarily the most important regression. Add `--top 10` to limit the displayed rows, not to apply a quality threshold.

A metric present in only one summary is displayed as `-` on the missing side, but that missing value is treated as zero when calculating its delta. Do not interpret such a delta as a measured improvement or regression. Compare runs with matching evaluated examples, splits, and metric coverage; this command does not check that they match.

Analyze mismatches from a prediction file:

```bash
python scripts/analyze_run.py "reports/runs/<run-id>/predictions.jsonl"
```

The mismatch samples in `summary.json` and `report.md` are capped at 12 entries across the run. For a field-by-field review, `analyze_run.py` scans every record in the saved prediction file and shows up to three example mismatches per field by default. Increase that display limit with:

```bash
python scripts/analyze_run.py \
  "reports/runs/<run-id>/predictions.jsonl" --examples-per-field 5
```

`--examples-per-field` changes only the displayed examples, not the mismatch counts. The table's `Average Score` is averaged over the detected mismatches for that field, not over all evaluated examples; use `summary.json` for aggregate field scores.

Mismatch reporting is selective, not a list of every unequal label. Enum, numeric, and boolean fields are flagged on unequal normalized values; company, title, and location are flagged when their normalized text score is below `1.0`. Skill lists are flagged only when soft list F1 is **below `0.8`**; equality is not flagged, and exact list F1 does not control this selection.

For example, expected skills `["Python", "AWS", "SQL"]` versus predicted `["Python", "AWS"]` score `0.8` and produce no skill mismatch entry despite omitting SQL. “No mismatches found” therefore does not establish perfect extraction or passing quality gates. Review aggregate scores and saved predictions separately; increasing `--examples-per-field` cannot reveal differences excluded by these thresholds.

For a quick smoke test:

```bash
python scripts/run_eval.py --limit 1
python scripts/run_benchmark.py --limit-per-split 1
```

Evaluation limits select the first eligible records, not a random sample. Live evaluation follows `data/labeled/labeled_jobs.jsonl` order; replay follows the saved prediction file's order. Any `--split` filter is applied before `--limit`, and `--limit-per-split N` selects up to N records separately from each benchmark split. Repeating a limited run on unchanged inputs selects the same IDs. Omit the limit to evaluate the entire selected split or dataset.

The eval runner:

- generates model predictions for each raw job posting
- validates predictions against the Pydantic schema
- compares predictions to labeled ground truth
- can run against the full dataset or a deterministic split
- reports strict exact-match metrics for enums, numbers, and booleans
- reports normalized text scores for company, title, and location
- reports exact and soft F1 scores for skill lists
- can fail the run when quality gates are not met
- records token usage and request latency for successfully completed extractions
- can estimate run cost from explicit per-token pricing inputs
- can replay saved predictions to regenerate reports without API calls
- can compare summary metrics across runs
- can summarize field-level mismatches from saved predictions
- can run a matched dev/test benchmark from one command
- writes run artifacts under `reports/runs/`

### Run artifact guide

Each `reports/runs/<run-id>/` directory contains:

- `summary.json` — machine-readable aggregate metrics, run configuration, usage, cost estimate, sample mismatches, and quality-gate results
- `report.md` — the same run summarized for human review
- `predictions.jsonl` — one expected/predicted record per completed example; use this file for replay and mismatch analysis
- `errors.jsonl` — written only when a live run stops on a model, parsing, or validation exception

Check `failed_examples` in `summary.json` and review `errors.jsonl` before treating a live run as complete. A partial run can still contain valid predictions for examples completed before the failure. Live extraction stops at the first extraction exception and exits with status `1` even if completed predictions pass every quality gate. `requested_examples` includes unattempted records; `failed_examples` counts encountered failures, not all unfinished records.

Evaluation runs atomically reserve separate directories with a timestamp prefix and a unique suffix in the run ID. Runs started in the same second therefore do not share or overwrite artifacts. Use the paths printed by the runner for replay and comparison rather than constructing a directory name from the timestamp alone.

For automation, `run_eval.py --summary-path-file PATH` writes the absolute generated `summary.json` path as UTF-8 text with a trailing newline. The destination's parent directory must already exist. Use a fresh handoff file for each invocation: an error before report generation does not refresh it. The path is written after reports are saved, including when quality gates or failed examples cause exit status `1`, so the handoff is not a success signal; always check the exit status.

Historical prompt comparison on the original 34-example set:

| Prompt | Overall | Required skills soft F1 | Nice-to-have skills soft F1 | Remote policy accuracy |
| --- | ---: | ---: | ---: | ---: |
| `extract_v1.txt` | 0.854 | 0.573 | 0.442 | 0.794 |
| `extract_v2.txt` | 0.864 | 0.661 | 0.473 | 0.824 |
| `extract_v3.txt` | 0.887 | 0.647 | 0.469 | 0.824 |
| `extract_v4.txt` | 0.889 | 0.674 | 0.479 | 0.853 |

## What comes next

High-value next improvements:
- tighten remote/location policy and labels, currently the largest non-skill error source
- add a small Streamlit or static HTML report viewer for benchmark artifacts
- add a provider abstraction for Anthropic/Gemini alongside OpenAI
- expand to about 100 reviewed labels once the current policy is stable

## Notes

Keep the labeling workflow human-in-the-loop: only corrected labels should become ground truth.

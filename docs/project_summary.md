# Project Summary

`structured-eval-job-postings` is a Python evaluation harness for measuring how well an LLM extracts structured fields from real AI/ML job postings.

## Problem

LLM demos often stop at "the model returned JSON." In production, that is not enough. Structured extraction systems need:

- a trusted schema
- reviewed ground truth
- repeatable evaluation
- field-level metrics
- prompt/version comparison
- regression checks that do not require live model calls

This project implements that loop for job-posting extraction.

## What It Does

The system extracts fields such as:

- company, title, seniority, employment type
- location and remote policy
- salary range
- required years of experience
- required and preferred skills
- clearance and sponsorship signals

It supports both human-in-the-loop labeling and benchmark evaluation:

```text
raw postings -> draft labels -> human review -> validated labels -> prompt eval -> benchmark report
```

## Technical Highlights

- Pydantic schema with enum and value validation
- JSONL dataset workflow for raw, labeled, and split records
- OpenAI SDK integration without a large orchestration framework
- Prompt versioning from `extract_v1.txt` through `extract_v4.txt`
- Deterministic dev/test split
- Strict exact metrics for enum, boolean, numeric, and salary fields
- Normalized text metrics for company/title/location
- Exact and soft F1 metrics for skill lists
- Replay mode for scoring saved predictions without model calls
- GitHub Actions CI with unit tests, label validation, and replay eval quality gate

## Current Dataset

- 64 reviewed labels
- 43 dev examples
- 21 test examples
- Roles include AI/ML engineering, agentic AI, MLOps, AI platform, full-stack AI, robotics, healthcare AI, fintech AI, and government/clearance roles

## Reproducing the benchmark

Run `make replay-benchmark` after installation. The [benchmark snapshot](benchmark_snapshot.md) shows the contribution of each field. The saved outputs score 0.905 overall when a rejected prediction receives zero. The test split scores 0.906, with 13 of its 21 examples previously used for prompt comparison.

The next evaluation should freeze a new, independently reviewed holdout. The [overlap checker](eval_protocol.md#screening-a-future-holdout) flags repeated IDs, employer and title matches and closely related text. Review remote-work eligibility and distinctions between required and preferred skills before measuring a new prompt.

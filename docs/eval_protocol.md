# Eval Protocol

This project evaluates structured extraction from job postings using reviewed JSONL labels, deterministic splits, and field-level scoring.

## Label creation

1. Raw postings live in `data/raw/job_postings.jsonl` with stable `id` values and posting text.
2. Draft labels can be generated with `scripts/label_next.py` or `scripts/label_batch.py` using the current extraction prompt.
3. Batch-generated labels are marked with `needs human review` in `labeling_notes` and should not be treated as ground truth until reviewed.
4. Reviewed labels live in `data/labeled/labeled_jobs.jsonl` and are validated against `JobPostingLabel` in `src/structured_eval/schema.py`.
5. Dataset integrity checks verify that raw records, labels, and split assignments have matching IDs and that no labels remain marked as draft.

## Dev/test split

Split assignments live in `data/splits/job_splits.jsonl`. They are generated deterministically from each job ID using `src/structured_eval/splits.py`, which hashes `seed:id` and maps the result into the configured split ratios.

The current checked-in split contains 43 dev examples and 21 test examples. The split is deterministic so future reruns keep the same examples in each split unless the seed, ratios, or input IDs change.

## Exposure and schema drift

The 34-example prompt comparison included 13 of the current 21 test IDs. The remaining eight have also been scored. Treat the whole 64-example set as development and regression data going forward. The historical assignments stay fixed so published scores can be checked.

The [offline replay](../reports/examples/README.md) joins IDs to the current reviewed labels and checks each saved prediction against today's schema. It assigns a rejected record zero across all 13 fields and also reports a valid-only mean. Ordinary live runs still stop at the first invalid extraction. The generic CLI replay uses the saved expected labels, so it serves a different purpose.

## Screening a future holdout

Prepare a separate JSONL file with one candidate per line. Use the same posting text you intend to evaluate. Supply the employer and title if known, or JSON null when missing.

```json
{"id":"new-001","company":"Example Co","title":"Data Engineer","text":"Maintain data infrastructure for a regional transit network."}
```

Run `python scripts/check_holdout.py candidates.jsonl`. It compares every candidate with the 64 existing postings and earlier candidates. Reused IDs, matching normalized employer and title, identical normalized text or a Jaccard similarity of at least 0.80 on five-word sequences trigger a nonzero exit. The current split has one flagged pair, `job-014` and `job-018`. It shares an employer and role.

Review flagged pairs manually. Keep related postings together, freeze the reviewed holdout and select prompts using only development data. This lexical screen can miss paraphrases. It cannot establish whether a model has seen a posting elsewhere.

## Overall score calculation

`overall_mean_score` is an equal-weight mean of these component scores from `src/structured_eval/evaluate.py`:

- exact accuracy for structured enum, numeric, and boolean fields: `seniority`, `employment_type`, `remote_policy`, `salary_min`, `salary_max`, `required_years_experience`, `security_clearance_required`, and `sponsorship_available`
- normalized text score for `company`, `title`, and `location`
- soft list F1 for `required_skills` and `nice_to_have_skills`

Exact accuracy for `company`, `title`, and `location` and exact list F1 for skill lists are reported as diagnostics but excluded from `overall_mean_score`. The overall uses normalized text scores and soft list F1 for those fields, respectively.

Field metrics are averaged over scored examples; skill-list F1 is computed per example and then averaged, not pooled across all skills in the dataset. Matching `null` values receive full credit for scored nullable scalar fields, as do two empty skill lists; a populated value or list compared with an absent one receives zero for that field. These examples remain in the averages, so high scores on sparse fields can reflect agreement that information is absent rather than successful extraction of populated values.

### Soft skill matching limitations

Technical suffixes such as `++`, `#` and the leading dot in `.NET` carry meaning. Tokenization keeps them, so `C#` and `C++` earn zero overlap when compared in isolation.

Soft list F1 is a lexical heuristic, not semantic grading. Phrase similarity uses token overlap after case/punctuation normalization, a small synonym map, and stopword removal. Precision averages each predicted phrase's best match against the expected phrases; recall does the reverse, then the two are combined as F1. Matches are independent, not one-to-one: the same phrase can supply the best match for multiple phrases.

Multiword synonym expansions contribute individual tokens: `RAG` and `retrieval-augmented generation` receive soft list F1 `1.0` but exact list F1 `0.0`; `GenAI` and `generative AI` also receive full soft credit. Earlier scorer versions treated each expansion as one token, under-scoring these pairs. Replay both saved prediction sets with the same corrected scorer before comparing runs; historical scores are not directly comparable across this correction.

For example, expected skills `["Python", "Python development"]` and predicted skills `["Python"]` receive soft list F1 `1.0`, because `development` is a stopword and both expected phrases match the same prediction. Exact list F1 is `2/3` for that example. Review exact and soft scores alongside the saved labels; a perfect soft score does not establish that every distinct requirement was extracted.

## Test split limitations

The test split has 21 examples. That is enough to catch large regressions and show the evaluation loop, but it is not large enough to make high-confidence claims about production performance across all job-posting formats, locations, industries, and compensation styles.

Small test-set changes can move field metrics noticeably, especially for sparse fields such as salary, sponsorship, clearance, and nice-to-have skills. Results should be read as portfolio-scale evidence of methodology, not as a production benchmark.

## Improvements with more time

- Capture the original provider model revision and prompt hash at generation time for the next run.
- Expand the reviewed dataset with more remote/hybrid, multi-location, salary, sponsorship, and clearance examples.
- Add a second label-review pass or spot audit for ambiguous fields such as remote policy and location.
- Keep prompt iteration on dev and reserve test for final checks; add a larger frozen test split before making stronger claims.
- Use provider-native structured output or JSON schema mode where available instead of relying only on post-hoc JSON extraction.

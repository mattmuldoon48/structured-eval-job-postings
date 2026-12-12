# Benchmark snapshot

The [64 saved predictions](../reports/examples/v4/predictions.jsonl) came from two runs of `gpt-4.1-mini` using `extract_v4.txt` on May 24, 2026. Run `make replay-benchmark` to reproduce these figures with the current labels and schema. The [machine-readable summary](../reports/examples/v4/summary.json) includes each input hash.

| Split | Records | Valid | All records | Valid only |
| --- | ---: | ---: | ---: | ---: |
| Full | 64 | 63 | 0.904604 | 0.918962 |
| Dev | 43 | 42 | 0.904117 | 0.925644 |
| Test | 21 | 21 | 0.905600 | 0.905600 |

## What changed

The historical full score was 0.920. The reviewed labels for `job-039` and `job-055` have since been corrected to remove overlaps between required and preferred skills. The original prediction for `job-055` puts computer vision, edge deployment and robotics in both lists. It fails the current schema, so the all-record score assigns it zero on all 13 fields. The scorer also now preserves language punctuation and expands multiword synonyms. These are changes to evaluation methodology. No new model predictions were generated.

## Field metrics on all 64 examples

| Metric | Score |
| --- | ---: |
| Company exact accuracy | 0.969 |
| Employment type exact accuracy | 0.953 |
| Location exact accuracy | 0.781 |
| Remote policy exact accuracy | 0.750 |
| Required years experience exact accuracy | 0.938 |
| Salary max exact accuracy | 0.984 |
| Salary min exact accuracy | 0.969 |
| Security clearance required exact accuracy | 0.984 |
| Seniority exact accuracy | 0.922 |
| Sponsorship available exact accuracy | 0.969 |
| Title exact accuracy | 0.922 |
| Company text similarity | 0.981 |
| Location text similarity | 0.897 |
| Title text similarity | 0.968 |
| Nice to have skills exact F1 | 0.646 |
| Required skills exact F1 | 0.696 |
| Nice to have skills soft F1 | 0.669 |
| Required skills soft F1 | 0.776 |


## Limitations

The test score is a regression reference. Thirteen of the 21 test postings were in the historical prompt comparison. One employer and role occur on both sides of the split. Remote-work policy and the boundary between required and preferred skills warrant further review. Matching missing values inflates accuracy for sparse fields such as salary.

## Prompt Iteration

Historical comparison on the original 34-example dataset:

| Prompt | Overall | Required skills soft F1 | Nice-to-have skills soft F1 | Remote policy accuracy |
| --- | ---: | ---: | ---: | ---: |
| `extract_v1.txt` | 0.854 | 0.573 | 0.442 | 0.794 |
| `extract_v2.txt` | 0.864 | 0.661 | 0.473 | 0.824 |
| `extract_v3.txt` | 0.887 | 0.647 | 0.469 | 0.824 |
| `extract_v4.txt` | 0.889 | 0.674 | 0.479 | 0.853 |

The historical table uses the original scorer. Only the 64-example v4 replay has a complete snapshot here.

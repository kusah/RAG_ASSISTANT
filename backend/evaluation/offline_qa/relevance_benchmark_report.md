
# VeritasRAG — Offline Relevance Evaluation

## Objective

Evaluate whether entity-aware filtering and acronym
canonicalization improve sentence relevance classification
without modifying pretrained model weights.

## Model

- cross-encoder/ms-marco-MiniLM-L2-v2
- CPU inference
- Cached offline model
- Acceptance threshold: 0.0
- PyTorch threads: 2

## Dataset

50 synthetic labelled query-sentence pairs:

- Development: 20
- Validation: 15
- Reserved test: 15

Question groups were separated across splits.

## Experiments

1. Original cross-encoder baseline
2. Hard entity filtering
3. Soft entity penalties: 1, 3, 5, 7
4. Entity canonicalization
5. Threshold sensitivity analysis

## Accuracy Results at Threshold 0.0

| Split | Baseline | Canonicalized |
|---|---:|---:|
| Development | 80.00% | 85.00% |
| Validation | 73.33% | 86.67% |
| Reserved test | 80.00% | 80.00% |

## Final Reserved Test Metrics

| Metric | Baseline | Canonicalized |
|---|---:|---:|
| Accuracy | 0.8000 | 0.8000 |
| Precision | 0.8333 | 0.8333 |
| Recall | 0.7143 | 0.7143 |
| F1 | 0.7692 | 0.7692 |
| Recall@3 | 0.6667 | 0.6667 |
| MRR@3 | 0.6667 | 0.6667 |
| True positives | 5 | 5 |
| True negatives | 7 | 7 |
| False positives | 1 | 1 |
| False negatives | 2 | 2 |

Ranking metrics use threshold-filtered candidates.

## Findings

- Hard filtering improved development precision
  but did not improve validation metrics.
- Soft entity penalties did not improve validation.
- Canonicalization recovered two relevant validation
  examples involving expanded HTTPS and CSV acronyms.
- Canonicalization did not improve reserved test
  classification accuracy.
- Expanded NLI relevance score improved from
  -11.890613 to -0.339967 but remained below
  the selected acceptance threshold.

## Performance

Reserved test amortized scoring time:

- Original: 6.1937 ms/pair
- Canonicalized: 6.4590 ms/pair
- Observed overhead: 4.28%

Single-run measurements are not sufficient for
general latency claims.

## Limitations

- Small synthetic dataset.
- Manually proposed labels.
- Only ten distinct question groups.
- Test examples were visible during dataset creation.
- Validation data informed preprocessing selection.
- Alias dictionary has limited coverage.
- Canonicalization can alter grammatical meaning.
- Entity ambiguity remains unresolved.
- Relevance is not equivalent to factual correctness.
- Results do not measure end-to-end RAG accuracy.

## Engineering Decision

Retain the original cross-encoder as the default.

Keep entity filtering and canonicalization as
experimental components.

Do not tune further using the reserved test results.

Future improvements require a larger, independently
labelled evaluation dataset.

Proceed to conflict detection and offline QA integration.

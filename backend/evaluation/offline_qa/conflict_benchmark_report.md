# VeritasRAG: Context-Aware Conflict Detection

## 1. Research Objective

Investigate whether linguistic context verification can reduce
false-positive conflict predictions produced by Natural Language
Inference (NLI) models in multi-document intelligence systems.

## 2. Experimental Configuration

- NLI model: cross-encoder/nli-MiniLM2-L6-H768
- Model revision: b95119ce93d3e065de6214e38cd4a97b0f2f2c6d
- Contradiction threshold: 0.80
- Execution device: CPU
- PyTorch threads: 2
- Linguistic analysis: spaCy en_core_web_sm
- Frozen candidate: B7
- Frozen commit: ff1055f7dcc0eb4d379b5a800077ce5b457622ee

## 3. Dataset

The synthetic benchmark contains 50 statement pairs.

| Split | Pairs | Conflicting | Non-conflicting |
|---|---:|---:|---:|
| Development | 20 | 6 | 14 |
| Validation | 15 | 4 | 11 |
| Reserved test | 15 | 4 | 11 |
| Total | 50 | 14 | 36 |

Dataset validation includes unique identifiers, duplicate-pair
detection, exact normalized cross-split statement leakage checks,
and label distribution validation.

The reserved dataset was evaluated after freezing B7.
It was not independently blinded.

## 4. Experimental Configurations

| Configuration | Description |
|---|---|
| B0 | Always predict no conflict |
| B1 | Forward NLI argmax |
| B2 | Forward contradiction threshold |
| B3 | Either-direction contradiction threshold |
| B4 | Bidirectional contradiction threshold |
| B5 | Context-aware and numeric property verification |
| B6 | Scope-preserving duration comparison |
| B7 | Semantic qualification and conservative abstention |

B7 preserves B6 decisions except when a positive conflict
prediction requires abstention due to semantic qualification.

## 5. Development and Validation Results

Combined development and validation results across 35 pairs:

| Configuration | F1-score |
|---|---:|
| B0 | 0.00% |
| B1 | 54.05% |
| B2 | 60.61% |
| B3 | 57.14% |
| B4 | 66.67% |
| B5 | 66.67% |
| B6 | 82.35% |
| B7 | 82.35% |

### B7 Combined Metrics

| Metric | Value |
|---|---:|
| True positives | 7 |
| True negatives | 10 |
| False positives | 0 |
| False negatives | 0 |
| Uncertain positives | 3 |
| Uncertain negatives | 15 |
| Precision | 100.00% |
| Recall | 70.00% |
| F1-score | 82.35% |
| Coverage | 48.57% |
| Abstention rate | 51.43% |
| Overall accuracy | 48.57% |
| Selective accuracy | 100.00% |

## 6. Reserved Dataset Evaluation

The frozen candidate was evaluated on 15 reserved pairs using
30 directional NLI predictions and one additional synthetic
warmup prediction.

| Metric | B4 | B5 | B6 | B7 |
|---|---:|---:|---:|---:|
| True positives | 4 | 1 | 1 | 1 |
| True negatives | 7 | 5 | 5 | 5 |
| False positives | 4 | 0 | 0 | 0 |
| False negatives | 0 | 0 | 0 | 0 |
| Uncertain positives | 0 | 3 | 3 | 3 |
| Uncertain negatives | 0 | 6 | 6 | 6 |
| Precision | 50% | 100% | 100% | 100% |
| Recall | 100% | 25% | 25% | 25% |
| F1-score | 66.67% | 40% | 40% | 40% |
| Coverage | 100% | 40% | 40% | 40% |
| Abstention rate | 0% | 60% | 60% | 60% |
| Overall accuracy | 73.33% | 40% | 40% | 40% |
| Selective accuracy | 73.33% | 100% | 100% | 100% |

Overall accuracy counts abstentions as unsuccessful decisions.
Recall includes abstained positive cases in its denominator.
Selective accuracy measures correctness among definitive decisions.

## 7. Principal Findings

Compared with B4, B7:

- Reduced observed false positives from four to zero.
- Increased precision by 50 percentage points.
- Reduced recall by 75 percentage points.
- Reduced F1-score by 26.67 percentage points.
- Introduced a 60% abstention rate.

B7 made six definitive decisions, all of which were correct.

However, B7 abstained on three of the four actual conflicts.

B4 achieved higher reserved recall, F1-score, overall accuracy,
and coverage.

B5, B6, and B7 produced identical reserved predictions.
Consequently, the reserved benchmark does not establish an
incremental benefit from B6 or B7 over B5.

B7 demonstrates a precision-recall trade-off rather than
universal superiority over the baseline.

## 8. Reserved Error Analysis

| Case | Expected | B7 Decision | Reason |
|---|---|---|---|
| CON-036 | Conflict | Uncertain | Object phrases differ |
| CON-037 | Conflict | Conflict | Matching numeric property |
| CON-038 | Conflict | Uncertain | Object phrases differ |
| CON-039 | Conflict | Uncertain | Predicates differ |

The results demonstrate limitations of strict linguistic
comparability checks, particularly when semantically comparable
claims use different objects or predicates.

These observations are documented for future research.
No post-test tuning is performed.

## 9. Computational Performance

Reserved evaluation mean latency per statement pair:

| Configuration | NLI (ms) | Decision (ms) | Combined (ms) |
|---|---:|---:|---:|
| B4 | 111.812 | 0.003 | 111.815 |
| B5 | 111.812 | 9.845 | 121.657 |
| B6 | 111.812 | 13.137 | 124.949 |
| B7 | 111.812 | 12.570 | 124.382 |

B7 introduced approximately 11.24% combined processing
overhead relative to B4 in this run.

NLI initialization and warmup: 4845.517 ms.

Linguistic initialization and warmup: 701.555 ms.

These measurements represent one sequential CPU experiment.
They do not establish statistically significant latency differences
or end-to-end API performance.

## 10. Regression and Safety Validation

| Test suite | Passed |
|---|---:|
| Duration comparison | 19/19 |
| Semantic qualification | 25/25 |
| Conflict benchmark integration | 26/26 |
| Complete regression suite | 1078/1078 |

The 70 new persistent tests cover duration extraction,
scope preservation, semantic qualification, conservative
abstention, metric calculation, and reserved split protection.

B7 abstained on all eight targeted qualification-related
adversarial regression cases.

These targeted tests are not independent evidence of
real-world generalization.

Test counts are not equivalent to code coverage.

## 11. Experimental Integrity

The original B7 freeze manifest was preserved.

Windows CRLF and Git LF fingerprint differences were reconciled
through a supplementary canonical Git integrity manifest.

All 14 frozen fingerprints were verified before and after
reserved inference.

Reserved evaluation exit code: 0.

### Research Artifacts

- conflict_b6_initial_manifest.json
- conflict_freeze_manifest.json
- conflict_b7_final_manifest.json
- conflict_b7_git_manifest.json
- conflict_b7_reserved_results.json

Original B7 manifest SHA-256:

da65f2b6ed6fbba89428301c7bff19fea52728450173e46ce4f85fe0c5822ef8

Canonical Git manifest SHA-256:

537bb19f03f1efa0436311d03b4054dc06c21bcad75c1d1a3a29f107bf93e051

Reserved report original working-file SHA-256:

0c8bbb665501275eedb27ef47c4bf0fdb51286e0e3a0c209c02488524c6a4e24

## 12. Limitations

- Small synthetic dataset.
- Reserved dataset not independently blinded.
- Exact linguistic matching limits semantic generalization.
- High abstention rate and low reserved recall.
- Only one definitive positive prediction on the reserved split.
- NLI probabilities are not calibrated factual certainty.
- Cached model weights were not independently fingerprinted.
- Single-run CPU latency measurements.
- No demonstrated real-world conflict detection performance.
- No demonstrated end-to-end hallucination reduction.

## 13. Proposed Production Integration

Expose potential conflicts separately from context-verified
conflicts.

Use bidirectional NLI as a screening signal and conservative
context verification for definitive conflict declarations.

Preserve uncertain cases for further investigation rather than
treating them as evidence of no conflict.

Reuse NLI scores to avoid unnecessary duplicate inference.

This is a proposed architecture, not an experimentally
validated production implementation.

## 14. Conclusion

VeritasRAG demonstrates that conservative linguistic verification
can reduce observed false-positive conflict declarations while
introducing substantial recall and coverage costs.

The reserved evaluation supports precision-oriented verification
with explicit uncertainty handling, but does not establish
overall superiority over bidirectional NLI.

B7 remains the frozen experimental candidate.

No post-test threshold adjustment, algorithm tuning, or reserved
dataset rerun is performed.

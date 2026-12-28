# VeritasRAG - Real-World Document Validation

## Objective

Evaluate offline extractive QA on real academic documents
and investigate false negatives in NLI-based verification.

## Documents

Three academic PDFs were inspected and ingested:

- Biochemistry: 26 pages
- Bioinformatics: 11 pages
- Genetics: 16 pages

The genetics document contained very little extractable
text, highlighting the limitations of text-only extraction.

## Sentence Extraction Improvements

- spaCy sentence segmentation
- Bullet-point handling
- Numbered-list handling
- Abbreviation handling
- Exact source text preservation
- Citation preservation

Ten dedicated extraction tests passed.

## NLI Context Experiment

On 12 synthetic development examples:

| Configuration | Precision | Recall | F1 | Accuracy |
|---|---:|---:|---:|---:|
| Full-context MiniLM2 | 1.00 | 0.75 | 0.8571 | 0.9167 |
| Local and full-context MiniLM2 | 1.00 | 0.75 | 0.8571 | 0.9167 |

Local-context verification did not improve binary support
classification. One positive ground-truth label also
required review because its context was underspecified.

## Comparative NLI Experiment

Fourteen development cases were evaluated, including
two real-document full-page examples.

| Configuration | Precision | Recall | F1 | Accuracy | Mean ms |
|---|---:|---:|---:|---:|---:|
| MiniLM2 | 1.00 | 0.8333 | 0.9091 | 0.9286 | 65.267 |
| DeBERTa | 1.00 | 0.8333 | 0.9091 | 0.9286 | 2852.166 |
| Simulated cascade | 1.00 | 0.8333 | 0.9091 | 0.9286 | 1238.877 |

Alternative model:

MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli

Revision:

6f5cf0a2b59cabb106aca4c287eed12e357e90eb

The larger model and simulated cascade did not improve
support classification on these examples.

The cascade invoked the secondary model in 2 of 14 cases.

## Engineering Decision

Retain the original MiniLM2 model and existing NLI
thresholds.

Do not modify the frozen B7 conflict detector.

## Provenance-Aware Extractive QA

Introduce source_matched_excerpts in the QA response.

Unverified excerpts require:

- Extractive answer mode
- An unsupported claim
- Exact source text and character offsets
- Valid evidence citation
- Complete extracted candidate membership
- Inconclusive NLI scores
- No identified conflict blocking the fallback

Excerpts remain separate from verified claims.

Twenty-two dedicated schema, service and mocked
pipeline tests passed.

## Real Offline API Smoke Test

Passed:

- Authentication
- PDF ingestion
- Authorized retrieval
- Relevant source excerpt recovery
- Exact provenance validation
- Unrelated question abstention
- Zero external LLM calls

The previously rejected tblastn statement became accessible
as an unverified source excerpt.

The semantic verification status remained insufficient_evidence.

An additional tblastx excerpt was also returned,
demonstrating remaining relevance-filtering limitations.

## Final Regression

Tests executed: 1298

Failures: 0
Errors: 0
Skipped: 0

Execution time: 51.357 seconds

## Limitations

- Small development dataset
- Repeated diagnostic examples
- No independently labelled new reserved test set
- Source provenance does not establish factual correctness
- Source matching does not independently establish relevance
- NLI contextual false negatives remain possible
- Text-only PDF extraction cannot reliably recover image content
- Cascade latency was simulated, not measured end-to-end
- Real-document smoke testing does not establish general QA accuracy

The frozen B7 reserved dataset was not re-executed
or used for post-test tuning.

## Future Work

- Independent document-level evaluation
- Improved relevance and contextual verification
- OCR support for image-based documents
- Calibrated verification and abstention
- Broader latency and resource benchmarking

# VeritasRAG — Retrieval Evaluation Report

## 1. Evaluation Objective

Evaluate the effectiveness of hybrid retrieval and Cross-Encoder reranking compared with standalone semantic vector retrieval and BM25 keyword retrieval.

## 2. Evaluation Dataset

- Documents: 5
- PDF pages: 110
- Indexed chunks: 973
- Total evaluation questions: 25
- Scored questions: 19
- Excluded development questions: 1
- Potentially unanswerable questions: 5
- Label status: preliminary_partial_corpus

## 3. Experimental Configuration

- Embedding model: all-MiniLM-L6-v2
- Reranking model: cross-encoder/ms-marco-MiniLM-L2-v2
- Fusion method: Reciprocal Rank Fusion
- Retrieval candidate K: 20
- Reranking candidate K: 10
- Final retrieval K: 5
- Random seed: 42
- PyTorch CPU threads: 2
- Model warmup: enabled

## 4. Empirical Results

| Method | R@1 | R@3 | R@5 | P@5 | MRR@5 | Hit@5 | Mean latency (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector | 0.1579 | 0.3421 | 0.3947 | 0.1053 | 0.3114 | 0.5263 | 24.87 |
| BM25 | 0.2632 | 0.3684 | 0.5526 | 0.1368 | 0.4228 | 0.6842 | 140.54 |
| Hybrid RRF | 0.1842 | 0.4474 | 0.6053 | 0.1474 | 0.3930 | 0.7368 | 149.87 |
| Baseline reranking | 0.4211 | 0.6316 | 0.6842 | 0.1789 | 0.6421 | 0.7895 | 299.73 |
| Context-aware reranking | 0.3947 | 0.5789 | 0.6579 | 0.1684 | 0.5807 | 0.7368 | 299.51 |

## 5. Key Findings

Standard Cross-Encoder reranking achieved the highest scores across all evaluated relevance metrics.

Compared with standalone vector retrieval, the standard reranking pipeline achieved approximately:

- 73.3% relative improvement in Recall@5.
- 106.2% relative improvement in MRR@5.
- 50.0% relative improvement in Hit Rate@5.

Hybrid retrieval improved known-evidence recall compared with either standalone retrieval method.

Document-title context enrichment did not improve aggregate retrieval performance over standard reranking on this evaluation set.

## 6. Architecture Decision

Standard Cross-Encoder reranking remains the default retrieval configuration. Context-aware reranking is retained as an optional experimental feature.

This decision is based on the observed evaluation results rather than the earlier single-query development experiment.

## 7. Limitations

- The evaluation corpus contains only five documents.
- Relevance annotations are preliminary and not exhaustive.
- Results represent retrieval of known labeled evidence rather than complete semantic relevance.
- The evaluation questions are not an independently collected external test set.
- Latency measurements represent a warmed local CPU environment.
- Reranking pipeline latency is calculated from measured retrieval, authorization and inference components.
- Model revisions and embedding contents are not fully captured by the corpus fingerprint.
- Unanswerable-question abstention, answer faithfulness and citation accuracy remain unevaluated.
- Statistical significance has not been established.

## 8. Reproducibility

Run the benchmark from the backend directory:

`python -m evaluation.retrieval_benchmark`

Detailed results, corpus fingerprints, configuration and per-query rankings are stored in `evaluation/results/benchmark_results.json`.

The benchmark completed successfully, with no detected corpus manifest changes between the initial and final audits.
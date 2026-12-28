
# VeritasRAG

### Trustworthy Multi-Document Intelligence and Evidence Verification Platform

![Python](https://img.shields.io/badge/Python-3.11-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![TypeScript](https://img.shields.io/badge/TypeScript-Typed_UI-3178C6)
![PyTorch](https://img.shields.io/badge/PyTorch-CPU_Inference-EE4C2C)
![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Database-orange)
![Tests](https://img.shields.io/badge/Regression_Tests-1308_Passed-brightgreen)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)
![Status](https://img.shields.io/badge/Status-Active_Development-yellow)

VeritasRAG is a security-conscious Retrieval-Augmented
Generation (RAG) platform designed to retrieve, generate,
verify, and filter evidence-grounded answers from multiple
PDF documents.

Unlike conventional RAG systems that directly return
LLM-generated responses, VeritasRAG introduces an
independent Natural Language Inference (NLI) verification
layer to identify unsupported claims, contradictions,
and conflicting evidence.

The project combines information retrieval, deep learning,
backend engineering, data integrity, authentication,
and automated software testing.

> **Development status: Active Development**
>
> The authenticated QA API, offline extractive QA pipeline,
> cross-document conflict detection, and React frontend are
> implemented. Production deployment, live external LLM
> reliability, and continuous feedback integration remain
> under development.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Key Features](#key-features)
- [System Architecture](#system-architecture)
- [Technology Stack](#technology-stack)
- [Document Ingestion Pipeline](#document-ingestion-pipeline)
- [Hybrid Retrieval](#hybrid-retrieval)
- [Retrieval Evaluation](#retrieval-evaluation)
- [Structured Answer Generation](#structured-answer-generation)
- [Neural Claim Verification](#neural-claim-verification)
- [Conflict Detection Research](#conflict-detection-research)
- [Answer Filtering](#answer-filtering)
- [Provenance-Aware QA](#provenance-aware-qa)
- [Frontend Workspace](#frontend-workspace)
- [Security and Data Integrity](#security-and-data-integrity)
- [Testing and Validation](#testing-and-validation)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [API Overview](#api-overview)
- [Limitations](#limitations)
- [Development Roadmap](#development-roadmap)
- [Author](#author)

---

## Problem Statement

Traditional RAG applications face several challenges:

- Semantic search can miss exact keywords and technical terms.
- Keyword search can miss semantically related information.
- Retrieved documents may contain contradictory information.
- LLMs may generate unsupported or fabricated claims.
- Valid citations do not necessarily establish factual support.
- Sensitive documents require strict access control.
- Uploaded documents may be duplicated or modified.
- Verification failures can result in unreliable answers
  if systems fall back to unverified generation.

VeritasRAG addresses these challenges through a modular
architecture combining hybrid retrieval, cross-encoder
reranking, structured generation, citation validation,
and independent neural claim verification.

---

## Key Features

### Secure Document Management

- JWT-based authentication.
- Password hashing using bcrypt.
- User-level document ownership.
- SHA-256 document integrity verification.
- Duplicate document detection.
- PDF format and size validation.
- Document processing lifecycle management.
- Authenticated, paginated document library.
- User-specific document listing and upload interface.
- Transaction rollback and best-effort cleanup on failure.

### Advanced Information Retrieval

- Dense semantic vector search.
- BM25 lexical retrieval.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Page-aware document chunking.
- Multi-document retrieval.
- Authorization-aware retrieval.
- Evidence provenance and page-level traceability.

### Evidence-Grounded Generation

- Provider-independent LLM abstraction.
- Gemini integration through an OpenAI-compatible API.
- Structured JSON answer generation.
- Offline extractive question answering.
- Source-preserving sentence and list-item extraction.
- Explicit extractive and generative answer modes.
- Atomic factual claims.
- Evidence ID validation.
- Explicit insufficient-evidence responses.
- Prompt-level protection against instructions embedded
  in retrieved documents.

### Neural Evidence Verification

- Local pretrained NLI model.
- Entailment, contradiction, and neutral classification.
- Independent claim-level verification.
- Configurable verification thresholds.
- Multi-evidence conflict detection.
- B7 cross-document conflict detection.
- Selective classification and uncertainty handling.
- Provenance-aware unverified source excerpts.
- Unsupported claim filtering.
- Preservation of generation-stage conflict warnings.
- Fail-closed verification behaviour.

### Software Engineering

- Modular FastAPI backend.
- React and TypeScript frontend.
- Authenticated question-answering REST API.
- Protected frontend routes and memory-based JWT sessions.
- SQLAlchemy ORM.
- Pydantic schema validation.
- Alembic database migrations.
- Docker containerization foundation.
- Automated unit, integration, and regression tests.
- Retrieval benchmarking and evaluation.

---

## System Architecture

VeritasRAG uses a modular full-stack architecture with an
authenticated React frontend and FastAPI backend.

```mermaid
flowchart TD

    U[User] --> F[React and TypeScript Frontend]
    F --> A[Authenticated FastAPI API]

    A --> B[PDF Ingestion]
    B --> C[Validation and SHA-256 Integrity]
    C --> D[Page-Aware Chunking]
    D --> E[MiniLM Embeddings]
    E --> H[(ChromaDB)]
    C --> I[(SQLite Metadata)]

    A --> J[Question Answering]
    J --> K[Authorization-Aware Retrieval]
    I --> K
    H --> K

    K --> L[Dense Vector Search]
    K --> M[BM25 Search]

    L --> N[RRF Fusion]
    M --> N

    N --> O[Cross-Encoder Reranking]
    O --> P[Authorized Evidence Context]

    P --> Q{Answer Mode}

    Q -->|Extractive| R[Local Sentence Selection]
    Q -->|Generative| S[External LLM Structured Generation]

    R --> T[Citation Validation]
    S --> T

    T --> V[Local NLI Claim Verification]
    V --> W[Verified Answer Filtering]

    P --> X[Optional B7 Conflict Analysis]

    W --> Y[Provenance-Aware Excerpts]
    P --> Y
    X --> Y

    Y --> Z[Validated QA Response]
    X --> Z

    Z --> F
```

Extractive QA can execute without an external generative
LLM once the required local models are cached.

Generative mode requires a configured external provider
and remains subject to structured-response validation.

---

## Technology Stack

| Layer | Technology |
|---|---|
| Programming language | Python 3.11 |
| Backend framework | FastAPI |
| ASGI server | Uvicorn |
| Data validation | Pydantic |
| ORM | SQLAlchemy |
| Relational database | SQLite |
| Database migrations | Alembic |
| Vector database | ChromaDB |
| PDF processing | PyMuPDF |
| Embedding model | all-MiniLM-L6-v2 |
| Lexical retrieval | BM25 |
| Rank fusion | Reciprocal Rank Fusion |
| Reranking model | ms-marco-MiniLM-L2-v2 |
| Verification model | nli-MiniLM2-L6-H768 |
| Deep learning framework | PyTorch |
| Model framework | Hugging Face Transformers |
| Embedding framework | Sentence Transformers |
| LLM provider | Gemini / OpenAI-compatible abstraction |
| Authentication | JWT, OAuth2 password flow |
| Password hashing | bcrypt |
| Document hashing | SHA-256 |
| Testing | unittest, unittest.mock |
| Containerization | Docker |
| Version control | Git and GitHub |
| Frontend | React, TypeScript, Tailwind CSS |
| Frontend tooling | Vite |
| Frontend routing | React Router |
| Sentence segmentation | spaCy |
| Planned production database | PostgreSQL |

---

## Document Ingestion Pipeline

The ingestion pipeline validates, processes, and indexes
uploaded PDF documents.

```text
PDF Upload
    |
    v
Authentication and Authorization
    |
    v
File Validation
    |
    v
SHA-256 Hash Calculation
    |
    v
Duplicate Detection
    |
    v
Page-Aware Text Extraction
    |
    v
Overlapping Text Chunking
    |
    v
MiniLM Embedding Generation
    |
    v
ChromaDB Indexing
    |
    v
Document Processing Completion
```

### Ingestion Configuration

| Parameter | Configuration |
|---|---|
| Supported file type | PDF |
| Maximum file size | 25 MB |
| Maximum page count | 500 |
| Chunk size | 1,000 characters |
| Chunk overlap | 200 characters |
| Chunk stride | 800 characters |
| Embedding dimensions | 384 |
| Embedding normalization | L2 normalization |
| Vector distance | Cosine distance |
| Hash algorithm | SHA-256 |

Page-aware chunking prevents chunks from crossing
document page boundaries and preserves page-level
citation information.

Scanned PDFs without extractable text are not currently
supported because OCR is not yet implemented.

### Document Lifecycle

```text
Pending --> Processing --> Completed
                 |
                 v
               Failed
```

Only authorized documents with completed processing
are eligible for retrieval.

---

## Hybrid Retrieval

VeritasRAG combines dense semantic retrieval with
sparse lexical retrieval.

### 1. Dense Semantic Search

Model:

```text
sentence-transformers/all-MiniLM-L6-v2
```

The model converts text into 384-dimensional normalized
embeddings.

Cosine similarity measures the relationship between
the query and document embeddings.

$$
\operatorname{cosine}(q,d)
=
\frac{q \cdot d}{\|q\|\|d\|}
$$

Dense retrieval helps identify semantically related
information even when the exact query terms differ
from the document text.

### 2. BM25 Lexical Retrieval

BM25 provides keyword-based retrieval using:

- Term frequency.
- Inverse document frequency.
- Document length normalization.
- Term-frequency saturation.

It complements semantic search when queries contain
technical terminology, identifiers, or exact keywords.

$$
BM25(D,Q)=
\sum_{t\in Q}
IDF(t)
\frac{f(t,D)(k_1+1)}
{f(t,D)+k_1(1-b+b\frac{|D|}{avgdl})}
$$

### 3. Reciprocal Rank Fusion

Vector and BM25 rankings are combined using RRF.

$$
RRF(d)=\sum_{r\in R}\frac{1}{k+rank_r(d)}
$$

The default fusion constant is:

```text
k = 60
```

RRF combines ranked results without requiring the
underlying retrieval scores to share the same scale.

### 4. Cross-Encoder Reranking

Model:

```text
cross-encoder/ms-marco-MiniLM-L2-v2
```

Unlike a bi-encoder that independently embeds queries
and documents, a cross-encoder jointly processes each
query-document pair to estimate relevance.

The default retrieval configuration is:

```text
Vector retrieval: 20 candidates
BM25 retrieval:   20 candidates
        |
        v
Reciprocal Rank Fusion
        |
        v
Top 10 fused candidates
        |
        v
Cross-Encoder Reranking
        |
        v
Top 5 evidence chunks
```

Reranking is applied only to selected candidates,
avoiding cross-encoder evaluation of the entire corpus.

---

## Retrieval Evaluation

An internal retrieval benchmark was conducted to compare
different retrieval strategies.

### Evaluation Dataset

| Metric | Value |
|---|---:|
| PDF documents | 5 |
| Document pages | 110 |
| Indexed chunks | 973 |
| Prepared questions | 25 |
| Scored questions | 19 |

One development question and five unanswerable candidate
questions were excluded from the scored retrieval benchmark.

### Benchmark Results

| Method | Recall@1 | Recall@3 | Recall@5 | Precision@5 | MRR@5 | Hit@5 | Mean latency |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vector search | 0.1579 | 0.3421 | 0.3947 | 0.1053 | 0.3114 | 0.5263 | 24.87 ms |
| BM25 | 0.2632 | 0.3684 | 0.5526 | 0.1368 | 0.4228 | 0.6842 | 140.54 ms |
| Hybrid RRF | 0.1842 | 0.4474 | 0.6053 | 0.1474 | 0.3930 | 0.7368 | 149.87 ms |
| Hybrid + Reranking | 0.4211 | 0.6316 | 0.6842 | 0.1789 | 0.6421 | 0.7895 | 299.73 ms |
| Context-Aware Reranking | 0.3947 | 0.5789 | 0.6579 | 0.1684 | 0.5807 | 0.7368 | 299.51 ms |

### Observed Improvements

Compared with vector-only retrieval, hybrid retrieval
with standard cross-encoder reranking achieved:

| Metric | Relative improvement |
|---|---:|
| Recall@5 | 73.3% |
| MRR@5 | 106.2% |

Hit@5 improved from 10/19 to 15/19 scored questions.

Standard cross-encoder reranking was selected as the
default configuration because it performed better than
the context-aware variant on this benchmark.

### Recall@5 Comparison

```mermaid
xychart-beta
    title "Recall@5 - Internal Retrieval Benchmark"
    x-axis ["Vector", "BM25", "Hybrid", "Reranked", "Context-Aware"]
    y-axis "Recall@5" 0 --> 1
    bar [0.3947, 0.5526, 0.6053, 0.6842, 0.6579]
```

These results are preliminary and based on a small
internal dataset with partially annotated relevance
judgments.

Reported retrieval latency represents observed warm
CPU component timings, not complete API or LLM response
latency.

The results do not establish statistical significance
or universal superiority over alternative approaches.

---

## Structured Answer Generation

Instead of relying on unrestricted natural-language
responses, VeritasRAG requests structured factual claims.

Example generated response:

```json
{
  "status": "answered",
  "claims": [
    {
      "claim": "The maximum PDF upload size is 25 MB.",
      "evidence_ids": ["E1"]
    }
  ]
}
```

Supported generation statuses:

| Status | Meaning |
|---|---|
| answered | Evidence-grounded claims generated |
| insufficient_evidence | Insufficient evidence to answer |
| conflicting_evidence | Generation reports disagreement between sources |

Every generated factual claim must reference one or more
provided evidence IDs.

Pydantic validation and citation validation reject
malformed responses and nonexistent evidence references.

The LLM is instructed to treat retrieved evidence and
user questions as untrusted data.

Structured output is currently requested through prompting
and validated locally rather than guaranteed through
provider-enforced JSON schemas.

Live provider connectivity and plain-text generation have
previously been tested using synthetic inputs.

The generative QA route is implemented. However, live
structured-response reliability is still under validation,
and invalid provider responses are rejected rather than
silently accepted.

---

## Neural Claim Verification

A valid citation does not necessarily mean that the
cited evidence supports the generated claim.

VeritasRAG therefore uses an independent Natural Language
Inference model to verify claim-evidence relationships.

### NLI Model Configuration

| Parameter | Value |
|---|---|
| Model | cross-encoder/nli-MiniLM2-L6-H768 |
| Architecture | Transformer sequence classifier |
| Encoder layers | 6 |
| Hidden dimensions | 768 |
| Attention heads | 12 |
| Parameters | 82,120,707 |
| Approximate FP32 parameter memory | 313.27 MiB |
| Maximum input sequence | 512 tokens |
| Inference device | CPU |
| Model loading | Lazy initialization |
| Inference mode | torch.inference_mode() |
| Entailment threshold | 0.80 |
| Contradiction threshold | 0.80 |

The model revision is pinned in the implementation.
Model weights are loaded using safetensors.

The verification model runs locally without sending
claim-verification inputs to an external NLI API.

### NLI Classification

The model receives:

- Premise: Retrieved evidence.
- Hypothesis: Generated factual claim.

It returns probabilities for three relationships.

| Relationship | Meaning |
|---|---|
| Entailment | Evidence supports the claim |
| Contradiction | Evidence contradicts the claim |
| Neutral | Evidence does not establish the claim |

Example:

```text
Premise:
The maximum PDF upload size is 25 MB.

Hypothesis:
The maximum PDF upload size is 50 MB.

Expected relationship:
Contradiction
```

### Claim-Level Verification Policy

| Evidence classification | Final claim status |
|---|---|
| At least one supporting source, no contradiction | supported |
| At least one contradicting source, no support | contradicted |
| Neither support nor contradiction reaches threshold | unsupported |
| Both support and contradiction exist | conflicting |

Verification is performed against the evidence cited
by each claim.

### Observed Real-Model Prediction

An integration test for an unsupported claim produced:

```json
{
  "entailment": 0.008080858737230301,
  "contradiction": 0.014397145248949528,
  "neutral": 0.9775220155715942
}
```

Final classification:

```text
unsupported
```

Observed verification and filtering time:

```text
38.94 ms
```

This is an individual warm CPU observation from the
combined regression run, not a representative latency
benchmark.

Model probabilities are not calibrated guarantees of
factual correctness.

---

## Conflict Detection Research

VeritasRAG includes B0-B7 experimental conflict detection
configurations combining bidirectional NLI, structural
comparability, numerical property analysis, duration scope,
and semantic qualification.

The selected B7 configuration was frozen before reserved
test evaluation.

### Reserved Conflict Evaluation

The reserved dataset contained 15 statement pairs,
including four positive conflict examples.

| Metric | B4 | B7 |
|---|---:|---:|
| Precision | 50.00% | 100.00% |
| Recall | 100.00% | 25.00% |
| F1-score | 66.67% | 40.00% |
| Coverage | 100.00% | 40.00% |
| Selective accuracy | 73.33% | 100.00% |
| False-positive conflicts | 4 | 0 |
| Uncertain decisions | 0 | 9 |

B7 prioritized conservative conflict declarations over
coverage. Its perfect observed precision was based on
one predicted positive conflict, and selective accuracy
was measured on six non-abstained decisions.

These small-sample results do not establish perfect
real-world conflict detection.

The frozen B7 algorithm is integrated as an optional
cross-document analysis stage in the production QA pipeline.

Conflict findings remain separate from individual claim
verification. Individually supported claims may still
disagree across documents.

Detailed report:

[Conflict detection benchmark](backend/evaluation/offline_qa/conflict_benchmark_report.md)

---

## Answer Filtering

After neural verification, generated claims are separated
into three collections:

```text
Generated Claims
       |
       v
Neural Claim Verification
       |
       +--> Supported Claims
       |
       +--> Rejected Claims
       |       |
       |       +--> Unsupported
       |       +--> Contradicted
       |
       +--> Conflicting Claims
       |
       v
VerifiedAnswer
```

The final response model includes:

- Answer verification status.
- Supported claims.
- Rejected claims.
- Conflicting claims.
- Total claim count.
- Generation-stage source conflict flag.
- Derived claim counts and support ratio.
- Claim-level evidence references.
- NLI prediction scores.

Rejected and conflicting claims are retained as
diagnostic information rather than accepted as
verified factual statements.

### Final Answer Status

| Condition | Status |
|---|---|
| All claims supported | verified |
| Some claims supported | partially_verified |
| No supported claims and no detected conflict | insufficient_evidence |
| No supported claims and an NLI conflict exists | conflicting_evidence |
| Generation reports a source conflict | conflicting_evidence |

Generation-stage conflict warnings take precedence
over the normal answer-status decision.

A generation-stage conflict warning is preserved
conservatively; it is not independent proof that
the underlying sources contradict each other.

### Support Ratio

$$
SupportRatio=
\frac{SupportedClaims}{TotalGeneratedClaims}
$$

For example:

```text
Generated claims: 3
Supported claims: 1
Rejected claims: 2

Support ratio: 33.33%
Final status: partially_verified
```

Support ratio measures the fraction of claims accepted
by the verification policy. It is not equivalent to
factual accuracy.

### Fail-Closed Behaviour

The verification subsystem rejects invalid citations,
inconsistent claim mappings, and oversized NLI inputs.

Verification errors are propagated rather than silently
returning the original unverified answer.

---

## Provenance-Aware QA

Real academic document testing identified cases where
correctly retrieved source statements were rejected by NLI.

Sentence extraction was improved using spaCy segmentation
and numbered-list and bullet-point handling.

### Alternative NLI Model Experiment

A development benchmark compared MiniLM2, DeBERTa, and a
simulated conditional cascade on 14 examples.

| Configuration | Precision | Recall | F1 | Accuracy | Mean latency |
|---|---:|---:|---:|---:|---:|
| MiniLM2 | 100% | 83.33% | 90.91% | 92.86% | 65.27 ms |
| DeBERTa | 100% | 83.33% | 90.91% | 92.86% | 2852.17 ms |
| Simulated cascade | 100% | 83.33% | 90.91% | 92.86% | 1238.88 ms |

The larger model did not improve support classification
on this development dataset. MiniLM2 was retained.

### Source-Matched Excerpts

In extractive mode, an unsupported statement may be
returned separately as a source-matched unverified excerpt
when its provenance and applicable safeguards are satisfied.

- Exact source text and character offsets.
- Valid evidence references.
- Complete extracted candidate membership.
- Inconclusive NLI scores.
- Conflict-aware suppression.

Source matching does not establish semantic support,
factual correctness, or independent question relevance.

The semantic verification status remains unchanged.

[Real-document validation report](backend/evaluation/real_document_validation_report.md)

---

## Frontend Workspace

The React frontend currently supports:

- User registration, login and logout.
- Protected routes.
- PDF upload and persistent document library.
- Paginated document listing.
- Document-specific and multi-document QA.
- Extractive and generative answer mode selection.
- Independent conflict and uncertainty warnings.
- Page-level citation and source context inspection.
- Pipeline performance statistics.

JWT access tokens are currently held in React memory.
Refreshing the page requires re-authentication.

Live external LLM reliability, persistent conversation
history, feedback collection, and deployment remain
development milestones.

---

## Security and Data Integrity

### Authentication

- JWT-based access tokens.
- OAuth2 password flow.
- bcrypt password hashing.
- Protected document upload endpoints.
- Authenticated document listing and QA endpoints.
- Server-side document ownership enforcement.
- No internal filesystem paths in document list responses.

### Document Authorization

- User-level document ownership.
- Ownership-aware vector and lexical retrieval.
- Completed-document filtering.
- Document metadata consistency validation.

### Document Integrity

- SHA-256 hashing.
- Streaming hash calculation.
- Per-user duplicate detection.
- File integrity checks during processing.
- Scoped vector cleanup on ingestion failure.

### Evidence Integrity

- Validation of generated evidence IDs.
- Claim-to-evidence consistency checks.
- Duplicate generated claim detection.
- Verification result count validation.
- Immutable verification response models.

### Model Safety

- Pinned NLI model revision.
- Safetensors model loading.
- Remote model code execution disabled.
- No silent truncation of oversized NLI inputs.
- Sanitized model-provider error handling.

### Data Privacy

Embeddings, retrieval, reranking, and NLI verification
run locally.

When an external LLM provider is enabled, the question
and selected evidence text are sent to that provider.

Sensitive documents should only be used after reviewing
the provider's data handling and retention policies.

API keys, uploaded documents, local databases, and
vector stores must not be committed to version control.

---

## Testing and Validation

VeritasRAG uses automated tests to validate individual
components, integration contracts, and failure handling.

### Latest Complete Backend Regression

```text
Tests executed:     1308
Failures:              0
Errors:                0
Skipped:               0
Execution time:  95.498s
Status:             PASS
```

This full regression run was recorded at the backend
milestone containing provenance-aware extractive QA.

An additional, separately executed suite of 10 authenticated
document-listing tests also passed, covering cross-user
isolation, invalid JWTs, pagination and internal-field
protection.

The latest complete regression count remains 1,298 until
a new full-suite execution is performed.

Real offline API testing also validated PDF ingestion,
retrieval, verification, source excerpts, unrelated-question
abstention, and zero calls to the external generative LLM.

Frontend build, lint and browser workflow testing are
performed separately.

### Historical 215-Test Combined Regression

```text
Ran 215 tests in 4.150s

OK
```

| Test suite | Passed |
|---|---:|
| Answer verification | 45 |
| Evidence context construction | 37 |
| Structured answer generation | 36 |
| Local NLI provider | 30 |
| Claim verification | 24 |
| LLM provider | 19 |
| Real NLI integration | 12 |
| Real answer-filtering integration | 12 |
| Total | 215 |

### Testing Techniques

| Testing technique | Purpose |
|---|---|
| Unit testing | Validate individual components |
| Integration testing | Validate interactions between components |
| Regression testing | Detect unintended behavioural changes |
| Confirmation testing | Confirm identified defects are corrected |
| Contract testing | Validate compatibility between schemas and services |
| Boundary value testing | Validate input limits |
| Negative testing | Reject invalid inputs |
| Decision table testing | Validate status-selection rules |
| Serialization testing | Validate response data representation |
| Data integrity testing | Preserve evidence and claim mappings |
| Fail-closed testing | Prevent unverified fallback behaviour |
| Real-model testing | Validate actual neural network inference |

### Real-Model Answer Filtering Tests

The integration suite validates:

1. Fully supported answers.
2. Numerical contradiction rejection.
3. Unsupported claim rejection.
4. Negation contradiction detection.
5. Mixed answer filtering.
6. Conflicting evidence detection.
7. Supported and conflicting claims.
8. Generation-stage conflict preservation.
9. Abstention preservation.
10. Evidence traceability.
11. Fabricated citation rejection.
12. Oversized input rejection.

### Run the Historical Selected Regression Suite

From the backend directory:

```bash
python -m unittest tests.test_answer_verification_service tests.test_nli_provider tests.test_claim_verification_service test_evidence_context_service test_answer_generation_service test_llm_provider tests.test_nli_integration tests.test_answer_verification_integration -v
```

The 215 passing tests represent the selected combined
regression suite, not the complete repository test count.

Synthetic integration tests establish behaviour for
controlled scenarios. They do not establish real-world
NLI accuracy or quantified hallucination reduction.

---

## Project Structure

```text
RAG_ASSISTANT/
├── README.md
├── backend/
│   ├── app/
│   │   ├── api/
│   │   ├── auth/
│   │   ├── crud/
│   │   ├── database/
│   │   ├── models/
│   │   ├── schemas/
│   │   └── services/
│   │       ├── conflict_linguistics/
│   │       ├── conflict_analysis_service.py
│   │       ├── extractive_answer_service.py
│   │       ├── source_matched_excerpt_service.py
│   │       ├── verified_qa_service.py
│   │       ├── nli_provider.py
│   │       └── llm_provider.py
│   ├── alembic/
│   ├── evaluation/
│   │   ├── offline_qa/
│   │   └── real_document_validation_report.md
│   ├── tests/
│   ├── requirements.txt
│   └── Dockerfile
└── frontend/
    ├── src/
    │   ├── api/
    │   ├── components/
    │   ├── context/
    │   ├── pages/
    │   ├── types/
    │   └── App.tsx
    ├── package.json
    └── vite.config.ts
```

Some additional service modules and root-level backend
tests are omitted from this overview for readability.

---

## Getting Started

### Prerequisites

- Python 3.11.
- Git.
- Sufficient memory and disk space for local models.
- Internet access for initial model downloads.
- Node.js and npm for frontend development.
- LLM API credentials only when using external generation.
- Docker Desktop (optional).

### 1. Clone the Repository

```bash
git clone https://github.com/kusah/RAG_ASSISTANT.git
cd RAG_ASSISTANT/backend
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
pip check
```

For CPU-only environments, use a compatible CPU
distribution of PyTorch to avoid unnecessary CUDA
dependencies.

### 4. Configure Environment Variables

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Linux or macOS:

```bash
cp .env.example .env
```

Configure the required settings using `.env.example`
and the application configuration as references.

Required configuration includes:

- Database connection settings.
- JWT signing secret.
- LLM provider selection.
- LLM API credentials.
- LLM model configuration.

Generate a secure signing secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

Never commit the populated `.env` file.

### 5. Apply Database Migrations

```bash
alembic upgrade head
```

Back up existing databases before applying migrations
to environments containing important data.

### 6. Start the Backend

```bash
uvicorn app.main:app --reload
```

Swagger UI:

```text
http://127.0.0.1:8000/docs
```

OpenAPI schema:

```text
http://127.0.0.1:8000/openapi.json
```

### 7. Start the Frontend

Open a second terminal from the repository root:

```bash
cd frontend
npm ci
npm run dev
```

Frontend:

```text
http://127.0.0.1:5173
```

The Vite development proxy forwards `/api` requests to
the FastAPI backend at `127.0.0.1:8000`.

To validate the frontend:

```bash
npm run build
npm run lint
```

The development proxy is not a production reverse proxy.

### Docker

A backend Dockerfile is available as a containerization
foundation.

The final CPU-optimized image, persistent volume
configuration, and production deployment workflow
remain under development.

---

## API Overview

| Method | Endpoint | Description |
|---|---|---|
| GET | / | Application root |
| POST | /auth/register | Register a user |
| POST | /auth/login | Authenticate a user |
| POST | /auth/token | Obtain an access token |
| GET | /auth/me | Authenticated user information |
| GET | /documents | Paginated private document library |
| POST | /documents/upload | Upload and process a PDF |
| POST | /qa/ask | Authenticated verified QA |
| GET | /docs | Interactive API documentation |
| GET | /openapi.json | OpenAPI specification |

### Example QA Request

```json
{
  "query": "What is the retention period?",
  "document_id": null,
  "answer_mode": "extractive",
  "enable_conflict_analysis": true
}
```

Protected endpoints require a valid bearer token.

A null document ID enables retrieval across the
authenticated user's available documents. A specific
document ID restricts retrieval to that authorized document.

---

## Limitations

- Currently supports text-extractable PDF documents.
- OCR, image understanding, and multimodal retrieval
  are not implemented.
- Fixed character-based chunking may not preserve all
  semantic boundaries.
- Embedding and reranking models have finite token limits.
- NLI verification operates on cited evidence rather than
  exhaustively checking every available document.
- NLI probabilities are not calibrated truth probabilities.
- Broad document summaries are not reliably handled by
  the current extractive QA configuration.
- Source-matched excerpts may include irrelevant statements.
- Contextual NLI false negatives remain possible.
- Live external LLM responses may fail structured validation.
- Complex multi-hop reasoning may require joint evidence
  verification.
- Generation-stage conflict warnings are not independently
  confirmed source contradictions.
- External LLM generation requires network access.
- Prompt-level injection mitigation is not a guarantee
  against adversarial inputs.
- SQLite is currently used for local development.
- Full production concurrency and load testing are pending.
- The retrieval benchmark is preliminary.
- Real-world hallucination reduction has not yet been
  quantitatively established.

---

## Development Roadmap

### Completed Backend Milestones

- [x] Secure authentication and PDF ingestion
- [x] Document integrity and authorization
- [x] Hybrid retrieval and cross-encoder reranking
- [x] Structured answer generation implementation
- [x] Neural claim verification
- [x] B0-B7 conflict detection experiments
- [x] Frozen B7 reserved evaluation
- [x] Production conflict detection integration
- [x] Offline extractive QA
- [x] Authenticated verified QA API
- [x] Provenance-aware source excerpts
- [x] Real-document offline validation
- [x] 1,298-test complete backend regression
- [x] Authenticated document listing security tests

### Frontend Milestones

- [x] React and TypeScript foundation
- [x] Authentication interface
- [x] Private document library and PDF upload
- [x] Document-specific and multi-document QA interface
- [x] Citation and evidence visualization
- [x] Conflict and uncertainty indicators
- [ ] Complete browser acceptance and automated frontend tests
- [ ] Live external LLM reliability improvements
- [ ] User feedback collection
- [ ] Persistent conversation history

### Production Milestones

- [x] Backend Dockerfile foundation
- [ ] Full-stack Docker Compose
- [ ] Persistent production storage
- [ ] Production session and security hardening
- [ ] CI/CD
- [ ] Load and concurrency testing
- [ ] Cloud deployment
- [ ] Public demonstration

### Future Research

- [ ] Independently labelled evaluation datasets
- [ ] End-to-end QA accuracy and coverage measurement
- [ ] Contextual relevance improvements
- [ ] OCR and multimodal document processing
- [ ] Calibrated verification and uncertainty
- [ ] Research publication and novelty assessment

---

## Author

**Kunal Sah**

Computer Science and Engineering  
Vellore Institute of Technology, Vellore

Interests:

- Artificial Intelligence and Machine Learning
- Retrieval-Augmented Generation
- Natural Language Processing
- Information Retrieval
- Backend and Software Engineering
- Data Engineering
- Trustworthy AI Systems

GitHub: [github.com/kusah](https://github.com/kusah)

---

## Acknowledgements

This project builds upon open-source technologies
and pretrained models provided by:

- FastAPI
- PyTorch
- Hugging Face
- Sentence Transformers
- ChromaDB
- SQLAlchemy
- PyMuPDF
- Pydantic

The pretrained embedding, reranking, and NLI models
are used for inference rather than trained from scratch.

---

**VeritasRAG - Retrieve. Generate. Verify.**

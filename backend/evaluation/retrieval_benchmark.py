import json
import hashlib
import platform
import random

from pathlib import Path
from time import perf_counter
from datetime import datetime, timezone

import torch

from sqlalchemy import select

from app.models.user import User
from app.models.document import Document
from app.database.database import SessionLocal

from app.services.vector_store import collection

from app.services.authorized_retrieval_service import (
    search_authorized_chunks,
)

from app.services.authorized_bm25_service import (
    search_authorized_bm25,
)

from app.services.hybrid_retrieval_service import (
    search_hybrid_chunks,
)

from app.services.document_context_service import (
    build_document_contexts,
)

from app.services.reranking_service import (
    rerank_chunks,
    get_reranker_model,
)

from evaluation.metrics import (
    evaluate_retrieval,
    aggregate_metrics,
    summarize_latency,
)


USER_ID = 1

TOP_K = 5
CANDIDATE_K = 20
RERANK_K = 10

K_VALUES = [1, 3, 5]

METHODS = [
    "vector",
    "bm25",
    "hybrid",
    "baseline_reranking",
    "context_aware_reranking",
]

BASE_DIR = Path(__file__).resolve().parent

GROUND_TRUTH_PATH = BASE_DIR / "ground_truth.json"

RESULTS_DIR = BASE_DIR / "results"

SEED = 42


def evidence_key(metadata):

    if metadata["user_id"] != USER_ID:
        raise RuntimeError("Unauthorized evidence detected.")

    return (
        metadata["document_id"],
        metadata["chunk_index"],
    )


def timed_call(function):

    start = perf_counter()

    result = function()

    elapsed = perf_counter() - start

    return result, elapsed


def load_ground_truth():

    data = json.loads(
        GROUND_TRUTH_PATH.read_text(encoding="utf-8")
    )

    questions = data["questions"]

    if len(questions) != 25:
        raise ValueError("Expected 25 questions.")

    if len({q["id"] for q in questions}) != len(questions):
        raise ValueError("Duplicate question IDs.")

    return data


def audit_corpus(db):

    documents = db.execute(
        select(Document).where(
            Document.user_id == USER_ID,
            Document.processing_status == "completed",
        ).order_by(Document.id)
    ).scalars().all()

    manifest = []
    available_keys = set()

    for doc in documents:

        ingestion_id = Path(doc.filepath).stem

        result = collection.get(
            where={
                "$and": [
                    {"user_id": USER_ID},
                    {"document_id": doc.id},
                    {"sha256_hash": doc.sha256_hash},
                    {"ingestion_id": ingestion_id},
                    {"has_page_metadata": True},
                ]
            },
            include=["documents", "metadatas"],
        )

        ids = result["ids"]
        texts = result["documents"]
        metadata = result["metadatas"]

        if not (
            len(ids)
            == len(texts)
            == len(metadata)
            == doc.chunk_count
        ):
            raise RuntimeError(
                f"Chunk count mismatch: document {doc.id}"
            )

        records = []

        for chunk_id, text, meta in zip(
            ids, texts, metadata
        ):

            key = evidence_key(meta)

            if key in available_keys:
                raise RuntimeError("Duplicate evidence key.")

            available_keys.add(key)

            records.append({
                "chunk_id": chunk_id,
                "metadata": meta,
                "text_sha256": hashlib.sha256(
                    text.encode("utf-8")
                ).hexdigest(),
            })

        records.sort(key=lambda item: item["chunk_id"])

        chunk_digest = hashlib.sha256(
            json.dumps(
                records,
                sort_keys=True,
                ensure_ascii=False,
            ).encode("utf-8")
        ).hexdigest()

        manifest.append({
            "document_id": doc.id,
            "filename": doc.filename,
            "sha256_hash": doc.sha256_hash,
            "ingestion_id": ingestion_id,
            "page_count": doc.page_count,
            "chunk_count": doc.chunk_count,
            "chunk_digest": chunk_digest,
        })

    fingerprint = hashlib.sha256(
        json.dumps(
            manifest,
            sort_keys=True,
            ensure_ascii=False,
        ).encode("utf-8")
    ).hexdigest()

    return manifest, available_keys, fingerprint


def relevant_keys(question):

    return {
        (
            item["document_id"],
            item["chunk_index"],
        )
        for item in question["relevant_chunks"]
    }


def validate_labels(questions, available_keys):

    for question in questions:

        relevant = relevant_keys(question)

        if not relevant.issubset(available_keys):

            missing = relevant - available_keys

            raise RuntimeError(
                f"{question['id']}: missing evidence {missing}"
            )

        if (
            question["category"] != "unanswerable_candidate"
            and not relevant
        ):
            raise RuntimeError(
                f"{question['id']}: empty relevance labels."
            )


def run_query(db, query, rng):

    rankings = {}
    timings = {}

    # Rotate execution order to reduce systematic
    # warm-cache advantages between retrieval methods.

    retrieval_methods = ["vector", "bm25", "hybrid"]

    rng.shuffle(retrieval_methods)

    hybrid_candidates = None

    for method in retrieval_methods:

        if method == "vector":

            result, elapsed = timed_call(
                lambda: search_authorized_chunks(
                    db=db,
                    query=query,
                    user_id=USER_ID,
                    top_k=TOP_K,
                )
            )

            rankings[method] = [
                evidence_key(meta)
                for meta in result["metadatas"][0]
            ]

            timings[method] = elapsed

        elif method == "bm25":

            result, elapsed = timed_call(
                lambda: search_authorized_bm25(
                    db=db,
                    query=query,
                    user_id=USER_ID,
                    top_k=TOP_K,
                )
            )

            rankings[method] = [
                evidence_key(item.metadata)
                for item in result
            ]

            timings[method] = elapsed

        else:

            hybrid_candidates, elapsed = timed_call(
                lambda: search_hybrid_chunks(
                    db=db,
                    query=query,
                    user_id=USER_ID,
                    top_k=RERANK_K,
                    candidate_k=CANDIDATE_K,
                )
            )

            rankings[method] = [
                evidence_key(item.metadata)
                for item in hybrid_candidates[:TOP_K]
            ]

            timings[method] = elapsed

    contexts, authorization_time = timed_call(
        lambda: build_document_contexts(
            db=db,
            user_id=USER_ID,
            candidates=hybrid_candidates,
        )
    )

    rerank_methods = [
        "baseline_reranking",
        "context_aware_reranking",
    ]

    rng.shuffle(rerank_methods)

    inference_timings = {}

    for method in rerank_methods:

        document_contexts = (
            contexts
            if method == "context_aware_reranking"
            else None
        )

        result, elapsed = timed_call(
            lambda: rerank_chunks(
                query=query,
                candidates=hybrid_candidates,
                top_k=TOP_K,
                document_contexts=document_contexts,
            )
        )

        rankings[method] = [
            evidence_key(item.metadata)
            for item in result
        ]

        inference_timings[method] = elapsed

        timings[method] = (
            timings["hybrid"]
            + authorization_time
            + elapsed
        )

    return rankings, timings, inference_timings


def main():

    torch.set_num_threads(2)

    rng = random.Random(SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    db = SessionLocal()

    try:

        data = load_ground_truth()

        questions = data["questions"]

        manifest, available_keys, fingerprint = (
            audit_corpus(db)
        )

        validate_labels(questions, available_keys)

        print("=" * 75)
        print("VERITASRAG RETRIEVAL BENCHMARK")
        print("=" * 75)

        print("Documents:", len(manifest))
        print("Evidence chunks:", len(available_keys))
        print("Questions:", len(questions))
        print("Label status:", data["label_status"])
        print("Corpus fingerprint:", fingerprint)

        print("\nLoading reranker model...")

        _, model_load_time = timed_call(
            get_reranker_model
        )

        print(
            f"Reranker load time: {model_load_time:.4f}s"
        )

        print("\nWarming retrieval pipeline...")

        run_query(
            db,
            "Document analysis and technical information",
            rng,
        )

        print("Warmup completed.\n")

        metric_results = {
            method: {
                k: [] for k in K_VALUES
            }
            for method in METHODS
        }

        latency_results = {
            method: [] for method in METHODS
        }

        inference_results = {
            "baseline_reranking": [],
            "context_aware_reranking": [],
        }

        detailed_results = []

        scored_questions = 0

        for index, question in enumerate(
            questions, start=1
        ):

            query = question["query"]

            relevant = relevant_keys(question)

            rankings, timings, inference = run_query(
                db, query, rng
            )

            is_scored = (
                bool(relevant)
                and not question.get(
                    "development_query", False
                )
                and question["category"]
                != "unanswerable_candidate"
            )

            if is_scored:
                scored_questions += 1

            record = {
                "id": question["id"],
                "category": question["category"],
                "query": query,
                "included_in_aggregate": is_scored,
                "relevant_chunks": sorted(relevant),
                "methods": {},
            }

            print(
                f"[{index:02d}/{len(questions)}] "
                f"{question['id']} | "
                f"{question['category']}"
            )

            for method in METHODS:

                retrieved = rankings[method]

                method_record = {
                    "retrieved": retrieved,
                    "latency_ms": timings[method] * 1000,
                    "metrics": {},
                }

                if relevant:

                    for k in K_VALUES:

                        metrics = evaluate_retrieval(
                            retrieved,
                            relevant,
                            k=k,
                        )

                        method_record["metrics"][str(k)] = {
                            "recall": metrics.recall,
                            "precision": metrics.precision,
                            "reciprocal_rank":
                                metrics.reciprocal_rank,
                            "hit_rate": metrics.hit_rate,
                        }

                        if is_scored:

                            metric_results[method][k].append(
                                metrics
                            )

                if is_scored:

                    latency_results[method].append(
                        timings[method]
                    )

                    if method in inference:

                        inference_results[method].append(
                            inference[method]
                        )

                record["methods"][method] = method_record

            detailed_results.append(record)

        # Detect corpus changes during the benchmark.

        db.expire_all()

        _, _, final_fingerprint = audit_corpus(db)

        if final_fingerprint != fingerprint:

            raise RuntimeError(
                "Corpus changed during benchmark."
            )

        summary = {}

        for method in METHODS:

            summary[method] = {
                "metrics": {
                    str(k): aggregate_metrics(
                        metric_results[method][k]
                    )
                    for k in K_VALUES
                },
                "latency": summarize_latency(
                    latency_results[method]
                ),
            }

            if method in inference_results:

                summary[method]["reranking_latency"] = (
                    summarize_latency(
                        inference_results[method]
                    )
                )

        report = {
            "timestamp": datetime.now(
                timezone.utc
            ).isoformat(),
            "label_status": data["label_status"],
            "corpus_fingerprint": fingerprint,
            "corpus_manifest": manifest,
            "ground_truth_sha256": hashlib.sha256(
                GROUND_TRUTH_PATH.read_bytes()
            ).hexdigest(),
            "environment": {
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "torch_threads": torch.get_num_threads(),
            },
            "configuration": {
                "user_id": USER_ID,
                "top_k": TOP_K,
                "candidate_k": CANDIDATE_K,
                "rerank_k": RERANK_K,
                "seed": SEED,
                "k_values": K_VALUES,
            },
            "total_questions": len(questions),
            "scored_questions": scored_questions,
            "excluded_questions":
                len(questions) - scored_questions,
            "model_load_seconds": model_load_time,
            "summary": summary,
            "details": detailed_results,
        }

        output = RESULTS_DIR / "benchmark_results.json"

        output.write_text(
            json.dumps(
                report,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 100)
        print("RETRIEVAL BENCHMARK RESULTS")
        print("=" * 100)

        print(
            f"{'Method':<28}"
            f"{'R@1':>8}"
            f"{'R@3':>8}"
            f"{'R@5':>8}"
            f"{'P@5':>8}"
            f"{'MRR@5':>9}"
            f"{'Hit@5':>9}"
            f"{'Mean ms':>12}"
        )

        for method in METHODS:

            metrics = summary[method]["metrics"]

            latency = summary[method]["latency"]

            print(
                f"{method:<28}"
                f"{metrics['1']['recall']:>8.4f}"
                f"{metrics['3']['recall']:>8.4f}"
                f"{metrics['5']['recall']:>8.4f}"
                f"{metrics['5']['precision']:>8.4f}"
                f"{metrics['5']['mrr']:>9.4f}"
                f"{metrics['5']['hit_rate']:>9.4f}"
                f"{latency['mean_ms']:>12.2f}"
            )

        print("\nTotal questions:", len(questions))
        print("Scored questions:", scored_questions)

        print(
            "Excluded questions:",
            len(questions) - scored_questions,
        )

        print("Corpus unchanged: True")
        print("Results saved:", output)

        print("\nBENCHMARK COMPLETED SUCCESSFULLY")

    finally:

        db.close()


if __name__ == "__main__":

    main()
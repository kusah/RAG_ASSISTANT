
from time import perf_counter

from sqlalchemy.orm import Session

from app.schemas.answer import GeneratedAnswer

from app.schemas.verified_qa import (
    QAEvidence,
    RetrievalStatistics,
    PipelineTimings,
    VerifiedQAResponse,
)

from app.services.authorized_reranking_service import (
    search_reranked_chunks,
)

from app.services.evidence_context_service import (
    build_evidence_context,
)

from app.services.answer_generation_service import (
    generate_structured_answer,
)

from app.services.claim_verification_service import (
    verify_claims,
)

from app.services.answer_verification_service import (
    build_verified_answer,
)

from app.services.nli_provider import (
    get_nli_provider,
)

from app.schemas.conflict import ConflictAnalysis

from app.services.conflict_analysis_service import (
    analyze_conflicts,
)

from app.services.extractive_answer_service import (
    generate_extractive_answer,
)

from app.services.source_matched_excerpt_service import (
    build_source_matched_excerpts,
)

MAX_QUERY_LENGTH = 4000

DEFAULT_TOP_K = 5

DEFAULT_CANDIDATE_K = 20

DEFAULT_RERANK_K = 10


def elapsed_ms(start: float) -> float:

    return (perf_counter() - start) * 1000.0


def validate_positive_integer(
    value: int,
    name: str,
) -> None:

    if type(value) is not int or value <= 0:

        raise ValueError(
            f"{name} must be a positive integer."
        )


def answer_question(
    db: Session,
    query: str,
    user_id: int,
    document_id: int | None = None,
    top_k: int = DEFAULT_TOP_K,
    candidate_k: int = DEFAULT_CANDIDATE_K,
    rerank_k: int = DEFAULT_RERANK_K,
    context_aware: bool = False,
    enable_conflict_analysis: bool = False,
    answer_mode: str = "generative",
) -> VerifiedQAResponse:


    if type(answer_mode) is not str:

        raise TypeError(
            "answer_mode must be a string."
        )

    if answer_mode not in (
        "generative",
        "extractive",
    ):

        raise ValueError(
            "answer_mode must be generative or extractive."
        )

    pipeline_start = perf_counter()

    # -----------------------------------------
    # Stage 1: Validate input
    # -----------------------------------------

    if not isinstance(query, str):

        raise TypeError(
            "Query must be a string."
        )

    query = query.strip()

    if not query:

        raise ValueError(
            "Query cannot be empty."
        )

    if len(query) > MAX_QUERY_LENGTH:

        raise ValueError(
            "Query exceeds maximum length."
        )

    validate_positive_integer(
        user_id,
        "user_id",
    )

    validate_positive_integer(
        top_k,
        "top_k",
    )

    validate_positive_integer(
        candidate_k,
        "candidate_k",
    )

    validate_positive_integer(
        rerank_k,
        "rerank_k",
    )

    if document_id is not None:

        validate_positive_integer(
            document_id,
            "document_id",
        )

    if type(context_aware) is not bool:

        raise TypeError(
            "context_aware must be a boolean."
        )

    if not (
        1 <= top_k
        <= rerank_k
        <= candidate_k
        <= 100
    ):

        raise ValueError(
            "Expected top_k <= rerank_k "
            "<= candidate_k <= 100."
        )

    if type(enable_conflict_analysis) is not bool:

        raise TypeError(
            "enable_conflict_analysis must be a boolean."
        )

    # -----------------------------------------
    # Stage 2: Authorized retrieval
    # -----------------------------------------

    stage_start = perf_counter()

    candidates = search_reranked_chunks(
        db=db,
        query=query,
        user_id=user_id,
        document_id=document_id,
        top_k=top_k,
        candidate_k=candidate_k,
        rerank_k=rerank_k,
        context_aware=context_aware,
    )

    retrieval_ms = elapsed_ms(stage_start)

    # -----------------------------------------
    # Stage 3: Evidence context construction
    # -----------------------------------------

    stage_start = perf_counter()

    context = build_evidence_context(
        db=db,
        user_id=user_id,
        candidates=candidates,
    )

    context_ms = elapsed_ms(stage_start)

    # Enforce document-specific retrieval scope
    # before evidence is sent to the LLM.

    if document_id is not None:

        if any(
            item.document_id != document_id
            for item in context.items
        ):

            raise RuntimeError(
                "Unexpected document in evidence context."
            )

    # Optional analysis of authorized source evidence.

    conflict_analysis = ConflictAnalysis()

    if enable_conflict_analysis:

        conflict_analysis = analyze_conflicts(
        context
    )
    generation_ms = 0.0

    verification_ms = 0.0

    verifications = ()

    # -----------------------------------------
    # Stage 4: Structured answer generation
    # -----------------------------------------

    if not context.items:

        # No evidence: do not call the LLM.

        generated_answer = GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

    else:

        stage_start = perf_counter()

        if answer_mode == "generative":

            generated_answer = (
                generate_structured_answer(
                    query=query,
                    context=context,
                )
            )

        else:

            generated_answer = (
                generate_extractive_answer(
                    query=query,
                    context=context,
                )
            )

        generation_ms = elapsed_ms(stage_start)

        # -------------------------------------
        # Stage 5: Neural claim verification
        # -------------------------------------

        if generated_answer.claims:

            stage_start = perf_counter()

            provider = get_nli_provider()

            verifications = verify_claims(
                answer=generated_answer,
                context=context,
                provider=provider,
            )

            verification_ms = elapsed_ms(
                stage_start
            )

    # -----------------------------------------
    # Stage 6: Verified answer filtering
    # -----------------------------------------

    stage_start = perf_counter()

    verified_answer = build_verified_answer(
        answer=generated_answer,
        verifications=verifications,
    )

    # Construct unverified source excerpts separately
    # without changing semantic verification results.

    source_matched_excerpts = ()

    if answer_mode == "extractive":

        source_matched_excerpts = (
            build_source_matched_excerpts(
                answer=verified_answer,
                context=context,
                conflict_analysis=conflict_analysis,
            )
        )

    filtering_ms = elapsed_ms(stage_start)

    # -----------------------------------------
    # Stage 7: Evidence response construction
    # -----------------------------------------

    evidence = tuple(
        QAEvidence(
            evidence_id=item.evidence_id,
            document_id=item.document_id,
            document_name=item.document_name,
            page_number=item.page_number,
            chunk_index=item.chunk_index,
            text=item.text,
            reranker_score=item.reranker_score,
        )
        for item in context.items
    )

    # -----------------------------------------
    # Stage 8: Retrieval statistics
    # -----------------------------------------

    statistics = RetrievalStatistics(
        retrieved_candidates=len(candidates),
        selected_evidence=context.evidence_count,
        omitted_chunks=context.omitted_chunks,
        total_characters=context.total_characters,
    )

    # -----------------------------------------
    # Stage 9: Pipeline timings
    # -----------------------------------------

    timings = PipelineTimings(
        retrieval_ms=retrieval_ms,
        context_ms=context_ms,
        generation_ms=generation_ms,
        verification_ms=verification_ms,
        filtering_ms=filtering_ms,
        total_ms=elapsed_ms(pipeline_start),
        conflict_analysis_ms=conflict_analysis.elapsed_ms,
    )

    # -----------------------------------------
    # Stage 10: Validated QA response
    # -----------------------------------------

    return VerifiedQAResponse(
        question=query,
        answer=verified_answer,
        evidence=evidence,
        retrieval=statistics,
        timings=timings,
        conflict_analysis=conflict_analysis,
        answer_mode=answer_mode,

        source_matched_excerpts=source_matched_excerpts,
    )

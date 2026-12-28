from app.schemas.conflict import ConflictAnalysis

from app.schemas.verified_answer import VerifiedAnswer

from app.schemas.verified_qa import SourceMatchedExcerpt

from app.services.evidence_context_service import (
    EvidenceContext,
)

from app.services.extractive_answer_service import (
    split_sentences,
    MAX_SENTENCE_LENGTH,
)


NLI_THRESHOLD = 0.80

MAX_SOURCE_EXCERPTS = 20


def build_source_matched_excerpts(
    answer: VerifiedAnswer,
    context: EvidenceContext,
    conflict_analysis: ConflictAnalysis,
) -> tuple[SourceMatchedExcerpt, ...]:

    if not isinstance(answer, VerifiedAnswer):
        raise TypeError("Invalid verified answer.")

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    if not isinstance(conflict_analysis, ConflictAnalysis):
        raise TypeError("Invalid conflict analysis.")

    if answer.status not in {
        "insufficient_evidence",
        "partially_verified",
    }:
        return ()

    # Never promote claims during known source conflict.

    if (
        answer.source_conflict
        or answer.conflicting_claims
        or any(
            finding.decision != "no_conflict_detected"
            for finding in conflict_analysis.findings
        )
    ):
        return ()

    evidence_map = {
        item.evidence_id: item
        for item in context.items
    }

    if len(evidence_map) != len(context.items):
        raise ValueError("Duplicate evidence IDs.")

    excerpts = []
    seen = set()
    sentence_cache = {}

    for claim in answer.rejected_claims:

        if claim.status != "unsupported":
            continue

        if not claim.claim.strip():
            continue

        if len(claim.claim) > MAX_SENTENCE_LENGTH:
            continue

        if claim.claim in seen:
            continue

        # Both support and contradiction must remain
        # below the verification threshold.

        if any(
            result.prediction.entailment >= NLI_THRESHOLD
            or result.prediction.contradiction >= NLI_THRESHOLD
            for result in claim.evidence_results
        ):
            continue

        for result in claim.evidence_results:

            evidence = evidence_map.get(
                result.evidence_id
            )

            if evidence is None:
                raise ValueError(
                    "Claim references unavailable evidence."
                )

            if evidence.evidence_id not in sentence_cache:

                sentence_cache[evidence.evidence_id] = set(
                    split_sentences(evidence.text)
                )

            # Require a complete extracted candidate.
            # Arbitrary substring matching is insufficient.

            if claim.claim not in sentence_cache[
                evidence.evidence_id
            ]:
                continue

            start = evidence.text.find(claim.claim)

            if start < 0:
                continue

            # Multiple occurrences may have different scope.
            # Abstain from ambiguous provenance.

            if evidence.text.find(
                claim.claim,
                start + 1,
            ) >= 0:
                continue

            end = start + len(claim.claim)

            if evidence.text[start:end] != claim.claim:
                continue

            excerpts.append(
                SourceMatchedExcerpt(
                    evidence_id=evidence.evidence_id,
                    text=claim.claim,
                    start_char=start,
                    end_char=end,
                )
            )

            seen.add(claim.claim)

            # At most one excerpt per rejected claim.

            break

        if len(excerpts) >= MAX_SOURCE_EXCERPTS:
            break

    return tuple(excerpts)

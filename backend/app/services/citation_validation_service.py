from app.schemas.answer import GeneratedAnswer

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)


class CitationValidationError(ValueError):
    pass


def validate_citations(
    answer: GeneratedAnswer,
    context: EvidenceContext,
) -> dict[str, EvidenceItem]:

    if not isinstance(answer, GeneratedAnswer):
        raise TypeError("Invalid answer type.")

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    evidence_map = {
        item.evidence_id: item
        for item in context.items
    }

    if len(evidence_map) != len(context.items):
        raise CitationValidationError(
            "Duplicate evidence IDs in context."
        )

    cited_evidence = {}

    for claim in answer.claims:

        for evidence_id in claim.evidence_ids:

            if evidence_id not in evidence_map:

                raise CitationValidationError(
                    "Answer references unavailable evidence."
                )

            cited_evidence[evidence_id] = (
                evidence_map[evidence_id]
            )

    return cited_evidence
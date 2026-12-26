from app.schemas.conflict import (
    SourceClaim,
    MAX_SOURCE_CLAIMS,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)


class ConflictProvenanceError(ValueError):
    pass


def validate_source_claims(
    claims: tuple[SourceClaim, ...],
    context: EvidenceContext,
) -> dict[str, EvidenceItem]:

    # -----------------------------------------
    # Stage 1: Validate input types and limits
    # -----------------------------------------

    if not isinstance(claims, tuple):
        raise TypeError("Claims must be a tuple.")

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    if len(claims) > MAX_SOURCE_CLAIMS:
        raise ConflictProvenanceError(
            "Source claim limit exceeded."
        )

    # -----------------------------------------
    # Stage 2: Build evidence lookup
    # -----------------------------------------

    evidence_map = {
        item.evidence_id: item
        for item in context.items
    }

    if len(evidence_map) != len(context.items):
        raise ConflictProvenanceError(
            "Duplicate evidence IDs in context."
        )

    validated = {}

    seen_spans = set()

    # -----------------------------------------
    # Stage 3: Validate every source claim
    # -----------------------------------------

    for claim in claims:

        if not isinstance(claim, SourceClaim):
            raise TypeError("Invalid source claim type.")

        # Revalidate the schema at the service boundary.
        claim = SourceClaim.model_validate(claim)

        if claim.claim_id in validated:
            raise ConflictProvenanceError(
                "Duplicate source claim ID."
            )

        evidence = evidence_map.get(
            claim.evidence_id
        )

        if evidence is None:
            raise ConflictProvenanceError(
                "Source claim references unavailable evidence."
            )

        if claim.document_id != evidence.document_id:
            raise ConflictProvenanceError(
                "Source claim document mismatch."
            )

        # -------------------------------------
        # Stage 4: Validate character boundaries
        # -------------------------------------

        if not (
            0 <= claim.start_char
            < claim.end_char
            <= len(evidence.text)
        ):
            raise ConflictProvenanceError(
                "Source claim offsets exceed evidence bounds."
            )

        span = (
            claim.evidence_id,
            claim.start_char,
            claim.end_char,
        )

        if span in seen_spans:
            raise ConflictProvenanceError(
                "Duplicate source claim span."
            )

        # -------------------------------------
        # Stage 5: Exact source text verification
        # -------------------------------------

        original_text = evidence.text[
            claim.start_char:claim.end_char
        ]

        if original_text != claim.text:
            raise ConflictProvenanceError(
                "Source claim text does not match evidence."
            )

        seen_spans.add(span)

        validated[claim.claim_id] = evidence

    return validated

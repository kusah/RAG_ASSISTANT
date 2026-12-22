
from app.schemas.answer import GeneratedAnswer

from app.schemas.verification import ClaimVerification

from app.schemas.verified_answer import VerifiedAnswer


class AnswerVerificationError(ValueError):
    """Raised when verification results are inconsistent."""


def build_verified_answer(
    answer: GeneratedAnswer,
    verifications: tuple[ClaimVerification, ...],
) -> VerifiedAnswer:

    # Step 1: Validate input types

    if not isinstance(answer, GeneratedAnswer):

        raise AnswerVerificationError(
            "Invalid generated answer."
        )

    if not isinstance(verifications, tuple):

        raise AnswerVerificationError(
            "Verification results must be a tuple."
        )

    if any(
        not isinstance(result, ClaimVerification)
        for result in verifications
    ):

        raise AnswerVerificationError(
            "Invalid claim verification result."
        )

    # Step 2: Validate claim counts

    if len(answer.claims) != len(verifications):

        raise AnswerVerificationError(
            "Generated and verified claim counts "
            "do not match."
        )

    # Step 3: Handle abstention

    if answer.status == "insufficient_evidence":

        if answer.claims or verifications:

            raise AnswerVerificationError(
                "Abstention cannot contain claims."
            )

        return VerifiedAnswer(
            status="insufficient_evidence",
            total_claims=0,
        )

    if (
        answer.status not in {
            "answered",
            "conflicting_evidence",
        }
        or not answer.claims
    ):

        raise AnswerVerificationError(
            "Invalid generated response."
        )

    # Preserve generation-stage conflict warning

    source_conflict = (
        answer.status == "conflicting_evidence"
    )

    # Step 4: Initialize claim collections

    supported = []
    rejected = []
    conflicting = []

    seen_claims = set()

    # Step 5: Validate and partition claims

    for original, verified in zip(
        answer.claims,
        verifications,
    ):

        if original.claim != verified.claim:

            raise AnswerVerificationError(
                "Claim content does not match."
            )

        claim_key = " ".join(
            original.claim.split()
        ).casefold()

        if claim_key in seen_claims:

            raise AnswerVerificationError(
                "Duplicate generated claim."
            )

        seen_claims.add(claim_key)

        expected_ids = tuple(
            original.evidence_ids
        )

        actual_ids = tuple(
            result.evidence_id
            for result in verified.evidence_results
        )

        if expected_ids != actual_ids:

            raise AnswerVerificationError(
                "Claim evidence references do not match."
            )

        if verified.status == "supported":

            supported.append(verified)

        elif verified.status in {
            "unsupported",
            "contradicted",
        }:

            rejected.append(verified)

        elif verified.status == "conflicting":

            conflicting.append(verified)

        else:

            raise AnswerVerificationError(
                "Unknown claim verification status."
            )

    # Step 6: Determine answer-level status

    total_claims = len(answer.claims)

    if source_conflict:

        status = "conflicting_evidence"

    elif len(supported) == total_claims:

        status = "verified"

    elif supported:

        status = "partially_verified"

    elif conflicting:

        status = "conflicting_evidence"

    else:

        status = "insufficient_evidence"

    # Step 7: Construct validated response

    return VerifiedAnswer(
        status=status,
        source_conflict=source_conflict,
        supported_claims=tuple(supported),
        rejected_claims=tuple(rejected),
        conflicting_claims=tuple(conflicting),
        total_claims=total_claims,
    )

from math import isfinite
from typing import Protocol

from app.schemas.answer import GeneratedAnswer

from app.schemas.verification import (
    NLIPrediction,
    EvidenceVerification,
    ClaimVerification,
)

from app.services.evidence_context_service import (
    EvidenceContext,
)

from app.services.citation_validation_service import (
    validate_citations,
)


DEFAULT_ENTAILMENT_THRESHOLD = 0.80
DEFAULT_CONTRADICTION_THRESHOLD = 0.80


class NLIProvider(Protocol):

    def predict(
        self,
        premise: str,
        hypothesis: str,
    ) -> NLIPrediction:
        ...


def validate_threshold(
    value: float,
    name: str,
) -> None:

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not isfinite(value)
        or not 0.5 < value <= 1.0
    ):

        raise ValueError(f"Invalid {name}.")


def verify_claims(
    answer: GeneratedAnswer,
    context: EvidenceContext,
    provider: NLIProvider,
    entailment_threshold: float = (
        DEFAULT_ENTAILMENT_THRESHOLD
    ),
    contradiction_threshold: float = (
        DEFAULT_CONTRADICTION_THRESHOLD
    ),
) -> tuple[ClaimVerification, ...]:

    validate_threshold(
        entailment_threshold,
        "entailment threshold",
    )

    validate_threshold(
        contradiction_threshold,
        "contradiction threshold",
    )

    evidence_map = validate_citations(
        answer=answer,
        context=context,
    )

    if not answer.claims:

        return ()

    if not callable(getattr(provider, "predict", None)):

        raise TypeError("Invalid NLI provider.")

    verified_claims = []

    for claim in answer.claims:

        evidence_results = []

        has_support = False
        has_contradiction = False

        for evidence_id in claim.evidence_ids:

            evidence = evidence_map[evidence_id]

            prediction = provider.predict(
                premise=evidence.text,
                hypothesis=claim.claim,
            )

            if not isinstance(
                prediction,
                NLIPrediction,
            ):

                raise TypeError(
                    "Invalid NLI prediction."
                )

            evidence_results.append(
                EvidenceVerification(
                    evidence_id=evidence_id,
                    prediction=prediction,
                )
            )

            if (
                prediction.entailment
                >= entailment_threshold
            ):

                has_support = True

            if (
                prediction.contradiction
                >= contradiction_threshold
            ):

                has_contradiction = True

        if has_support and has_contradiction:

            status = "conflicting"

        elif has_contradiction:

            status = "contradicted"

        elif has_support:

            status = "supported"

        else:

            status = "unsupported"

        verified_claims.append(
            ClaimVerification(
                claim=claim.claim,
                status=status,
                evidence_results=tuple(
                    evidence_results
                ),
            )
        )

    return tuple(verified_claims)
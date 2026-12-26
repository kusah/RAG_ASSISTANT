
import unicodedata

from dataclasses import dataclass
from enum import Enum

from app.services.conflict_linguistics.claim_extraction_service import (
    ClaimFeatures,
    extract_claim_features,
)


class ComparabilityStatus(str, Enum):

    COMPARABLE = "comparable"

    NOT_COMPARABLE = "not_comparable"

    UNCERTAIN = "uncertain"


@dataclass(frozen=True)
class ComparabilityResult:

    status: ComparabilityStatus

    subject_match: bool

    subject_head_match: bool

    predicate_match: bool

    object_match: bool

    context_match: bool

    modal_match: bool

    reasons: tuple[str, ...]


def normalize_text(text: str | None) -> str:

    if text is None:
        return ""

    normalized = unicodedata.normalize(
        "NFKC",
        text,
    )

    return " ".join(
        normalized.casefold().split()
    )


def normalize_phrases(
    phrases: tuple[str, ...],
) -> tuple[str, ...]:

    return tuple(
        normalize_text(phrase)
        for phrase in phrases
    )


def compare_features(
    first: ClaimFeatures,
    second: ClaimFeatures,
) -> ComparabilityResult:

    if not isinstance(first, ClaimFeatures):
        raise TypeError("Invalid first claim.")

    if not isinstance(second, ClaimFeatures):
        raise TypeError("Invalid second claim.")

    subject_match = (
        bool(first.subject)
        and bool(second.subject)
        and normalize_text(first.subject)
        == normalize_text(second.subject)
    )

    subject_head_match = (
        bool(first.subject_head)
        and bool(second.subject_head)
        and normalize_text(first.subject_head)
        == normalize_text(second.subject_head)
    )

    predicate_match = (
        normalize_text(first.predicate)
        == normalize_text(second.predicate)
    )

    object_match = (
        normalize_phrases(first.objects)
        == normalize_phrases(second.objects)
    )

    context_match = (
        normalize_phrases(first.context_phrases)
        == normalize_phrases(second.context_phrases)
    )

    modal_match = (
        normalize_phrases(first.modals)
        == normalize_phrases(second.modals)
    )

    reasons = []

    if not first.subject or not second.subject:
        reasons.append(
            "Missing or ambiguous subject."
        )

    if not subject_match:
        reasons.append(
            "Subject phrases differ."
        )

    if not predicate_match:
        reasons.append(
            "Predicates differ."
        )

    if not object_match:
        reasons.append(
            "Object phrases differ."
        )

    if not context_match:
        reasons.append(
            "Context phrases differ."
        )

    if not modal_match:
        reasons.append(
            "Modal expressions differ."
        )

    if (
        first.complex_structure
        or second.complex_structure
    ):
        reasons.append(
            "Complex grammatical structure."
        )

    if reasons:

        status = ComparabilityStatus.UNCERTAIN

    else:

        status = ComparabilityStatus.COMPARABLE

        reasons.append(
            "Extracted structural features match."
        )

    return ComparabilityResult(
        status=status,
        subject_match=subject_match,
        subject_head_match=subject_head_match,
        predicate_match=predicate_match,
        object_match=object_match,
        context_match=context_match,
        modal_match=modal_match,
        reasons=tuple(reasons),
    )


def compare_claims(
    first: str,
    second: str,
) -> ComparabilityResult:

    first_features = extract_claim_features(
        first
    )

    second_features = extract_claim_features(
        second
    )

    return compare_features(
        first_features,
        second_features,
    )

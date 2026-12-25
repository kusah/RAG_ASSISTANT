import re
import unicodedata

from dataclasses import dataclass


MAX_CLAIM_LENGTH = 2000


QUALIFICATION_PATTERNS = {
    "existential": re.compile(
        r"\b(?:some|several|many|few|certain)\b",
        re.IGNORECASE,
    ),

    "frequency": re.compile(
        r"\b(?:usually|sometimes|often|occasionally|"
        r"generally|typically|frequently|rarely|"
        r"normally|mostly)\b",
        re.IGNORECASE,
    ),

    "approximation": re.compile(
        r"\b(?:approximately|about|around|roughly|"
        r"nearly|almost)\b",
        re.IGNORECASE,
    ),

    "uncertainty": re.compile(
        r"\b(?:may|might|could|possibly|probably|"
        r"potentially|perhaps|likely|unlikely)\b",
        re.IGNORECASE,
    ),

    "numeric_bounds": re.compile(
        r"\b(?:at least|at most|up to|"
        r"more than|less than|no more than|"
        r"no less than)\b",
        re.IGNORECASE,
    ),
}


@dataclass(frozen=True)
class QualificationResult:

    original_claim: str

    categories: tuple[str, ...]

    matched_terms: tuple[str, ...]

    @property
    def is_qualified(self) -> bool:
        return bool(self.categories)


def detect_semantic_qualification(
    claim: str,
) -> QualificationResult:

    if not isinstance(claim, str):
        raise TypeError("Claim must be a string.")

    if not claim.strip():
        raise ValueError("Claim cannot be empty.")

    if len(claim) > MAX_CLAIM_LENGTH:
        raise ValueError("Claim exceeds maximum length.")

    normalized = unicodedata.normalize(
        "NFKC",
        claim,
    ).casefold()

    normalized = " ".join(normalized.split())

    categories = []
    matched_terms = []

    for category, pattern in QUALIFICATION_PATTERNS.items():

        matches = list(pattern.finditer(normalized))

        if matches:

            categories.append(category)

            matched_terms.extend(
                match.group(0)
                for match in matches
            )

    return QualificationResult(
        original_claim=claim,
        categories=tuple(categories),
        matched_terms=tuple(
            dict.fromkeys(matched_terms)
        ),
    )

import re

from dataclasses import dataclass
from decimal import Decimal


DURATION_PATTERN = re.compile(
    r"(?P<preposition>after|for)\s+"
    r"(?P<value>[0-9]+(?:\.[0-9]+)?)\s+"
    r"(?P<unit>seconds?|minutes?|hours?|days?|weeks?)",
    re.IGNORECASE,
)

MAX_CLAIM_LENGTH = 2000
MAX_DURATION_LENGTH = 200



CLAIM_DURATION_PATTERN = re.compile(
    r"(?<!\w)"
    r"(?P<preposition>after|for)\s+"
    r"(?P<value>[0-9]+(?:\.[0-9]+)?)\s+"
    r"(?P<unit>seconds?|minutes?|hours?|days?|weeks?)"
    r"(?!\w)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DurationFeature:

    original_phrase: str

    preposition: str

    value: Decimal

    unit: str

    signature: str


def extract_duration(
    phrase: str,
) -> DurationFeature | None:

    if not isinstance(phrase, str):

        raise TypeError(
            "Duration phrase must be a string."
        )

    phrase = phrase.strip()

    if not phrase:

        raise ValueError(
            "Duration phrase cannot be empty."
        )

    if len(phrase) > MAX_DURATION_LENGTH:

        raise ValueError(
            "Duration phrase exceeds maximum length."
        )

    match = DURATION_PATTERN.fullmatch(phrase)

    if match is None:
        return None

    preposition = (
        match.group("preposition").casefold()
    )

    value = Decimal(match.group("value"))

    unit = (
        match.group("unit")
        .casefold()
        .removesuffix("s")
    )

    if value <= 0:
        return None

    signature = (
        f"{preposition} <NUM> {unit}"
    )

    return DurationFeature(
        original_phrase=phrase,
        preposition=preposition,
        value=value,
        unit=unit,
        signature=signature,
    )


def matching_duration_property(
    first: str,
    second: str,
) -> bool:

    duration_a = extract_duration(first)

    duration_b = extract_duration(second)

    if duration_a is None:
        return False

    if duration_b is None:
        return False

    return (
        duration_a.signature
        == duration_b.signature
        and duration_a.value
        != duration_b.value
    )
def build_duration_claim_signature(
    claim: str,
    duration_phrase: str,
) -> str | None:

    if not isinstance(claim, str):
        raise TypeError("Claim must be a string.")

    claim = claim.strip()

    if not claim:
        raise ValueError("Claim cannot be empty.")

    if len(claim) > MAX_CLAIM_LENGTH:
        raise ValueError(
            "Claim exceeds maximum length."
        )

    expected = extract_duration(duration_phrase)

    if expected is None:
        return None

    matches = list(
        CLAIM_DURATION_PATTERN.finditer(claim)
    )

    if len(matches) != 1:
        return None

    match = matches[0]

    actual = extract_duration(match.group(0))

    if actual is None:
        return None

    if actual.signature != expected.signature:
        return None

    if actual.value != expected.value:
        return None

    start, end = match.span("value")

    signature = (
        claim[:start]
        + "<NUM>"
        + claim[end:]
    )

    return " ".join(
        signature.casefold().split()
    )


def matching_duration_claim_scope(
    first_claim: str,
    second_claim: str,
    first_phrase: str,
    second_phrase: str,
) -> bool:

    if not matching_duration_property(
        first_phrase,
        second_phrase,
    ):
        return False

    first_signature = (
        build_duration_claim_signature(
            first_claim,
            first_phrase,
        )
    )

    second_signature = (
        build_duration_claim_signature(
            second_claim,
            second_phrase,
        )
    )

    return (
        first_signature is not None
        and second_signature is not None
        and first_signature == second_signature
    )
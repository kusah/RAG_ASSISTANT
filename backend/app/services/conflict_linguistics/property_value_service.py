
import unicodedata

from dataclasses import dataclass

from app.services.conflict_linguistics.claim_extraction_service import (
    get_nlp_model,
)


MAX_PHRASE_LENGTH = 2000


@dataclass(frozen=True)
class PropertySignature:

    original_phrase: str
    signature: str
    numeric_values: tuple[str, ...]
    numeric_count: int
    ambiguous: bool
    reasons: tuple[str, ...]


@dataclass(frozen=True)
class SafePropertySignature:

    original_phrase: str
    signature: str
    numeric_values: tuple[str, ...]
    masking_applied: bool
    ambiguous: bool
    reasons: tuple[str, ...]


def normalize_token(text: str) -> str:

    return unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()


def parse_phrase(phrase: str):

    if not isinstance(phrase, str):
        raise TypeError(
            "Phrase must be a string."
        )

    phrase = phrase.strip()

    if not phrase:
        raise ValueError(
            "Phrase cannot be empty."
        )

    if len(phrase) > MAX_PHRASE_LENGTH:
        raise ValueError(
            "Phrase exceeds maximum length."
        )

    doc = get_nlp_model()(phrase)

    numeric_tokens = [
        token
        for token in doc
        if token.like_num
    ]

    reasons = []

    if len(numeric_tokens) > 1:

        reasons.append(
            "Multiple numeric expressions."
        )

    if any(
        entity.label_ in {"DATE", "TIME"}
        and any(
            token.like_num
            for token in entity
        )
        for entity in doc.ents
    ):

        reasons.append(
            "Possible temporal expression."
        )

    return phrase, doc, numeric_tokens, reasons


def render_signature(
    doc,
    masked_indices: set[int],
) -> str:

    signature_tokens = []

    for token in doc:

        if token.i in masked_indices:

            signature_tokens.append("<NUM>")

        elif not token.is_space:

            signature_tokens.append(
                normalize_token(token.text)
            )

    return " ".join(signature_tokens)


def build_property_signature(
    phrase: str,
) -> PropertySignature:

    phrase, doc, numeric_tokens, reasons = (
        parse_phrase(phrase)
    )

    numeric_values = tuple(
        token.text
        for token in numeric_tokens
    )

    signature = render_signature(
        doc,
        {
            token.i
            for token in numeric_tokens
        },
    )

    return PropertySignature(
        original_phrase=phrase,
        signature=signature,
        numeric_values=numeric_values,
        numeric_count=len(numeric_values),
        ambiguous=bool(reasons),
        reasons=tuple(reasons),
    )


def build_safe_property_signature(
    phrase: str,
) -> SafePropertySignature:

    phrase, doc, numeric_tokens, reasons = (
        parse_phrase(phrase)
    )

    masked_indices = set()

    if len(numeric_tokens) == 1 and not reasons:

        token = numeric_tokens[0]

        if token.dep_ != "nummod":

            reasons.append(
                "Numeric token is not a numeric modifier."
            )

        if token.head.i <= token.i:

            reasons.append(
                "Possible identifier or unsupported numeric structure."
            )

        if token.head.pos_ not in {"NOUN", "PROPN"}:

            reasons.append(
                "Numeric governor is not a noun."
            )

        if not reasons:

            masked_indices.add(token.i)

    signature = render_signature(
        doc,
        masked_indices,
    )

    return SafePropertySignature(
        original_phrase=phrase,
        signature=signature,
        numeric_values=tuple(
            token.text
            for token in numeric_tokens
        ),
        masking_applied=bool(masked_indices),
        ambiguous=bool(reasons),
        reasons=tuple(reasons),
    )


import unicodedata

from dataclasses import dataclass

from evaluation.offline_qa.claim_extraction_service import (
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


def normalize_token(text: str) -> str:

    return unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()


def build_property_signature(
    phrase: str,
) -> PropertySignature:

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

    nlp = get_nlp_model()

    doc = nlp(phrase)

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

    signature_tokens = []

    numeric_values = []

    for token in doc:

        if token.like_num:

            numeric_values.append(
                token.text
            )

            signature_tokens.append(
                "<NUM>"
            )

        elif not token.is_space:

            signature_tokens.append(
                normalize_token(
                    token.text
                )
            )

    signature = " ".join(
        signature_tokens
    )

    return PropertySignature(
        original_phrase=phrase,
        signature=signature,
        numeric_values=tuple(
            numeric_values
        ),
        numeric_count=len(
            numeric_values
        ),
        ambiguous=bool(reasons),
        reasons=tuple(reasons),
    )

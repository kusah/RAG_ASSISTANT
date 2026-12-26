import re

from collections import deque
from dataclasses import dataclass
from functools import lru_cache

import spacy

from app.schemas.conflict import (
    MAX_SOURCE_CLAIMS,
    MAX_CLAIM_LENGTH,
    SourceClaim,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)

from app.services.conflict_provenance_service import (
    validate_source_claims,
)


MAX_CONTEXT_ITEMS = 20
MAX_CONTEXT_CHARACTERS = 50_000


BULLET_PATTERN = re.compile(
    r"(?m)^[ \t]*[-*•▪‣][ \t]+(?=\S)"
)


@dataclass(frozen=True)
class SourceClaimExtractionResult:

    claims: tuple[SourceClaim, ...]
    omitted_claims: int


@dataclass(frozen=True)
class _Candidate:

    evidence_id: str
    document_id: int
    text: str
    start_char: int
    end_char: int


@lru_cache(maxsize=1)
def get_sentencizer():

    nlp = spacy.blank("en")

    nlp.add_pipe("sentencizer")

    return nlp


def _trim_span(
    text: str,
    start: int,
    end: int,
) -> tuple[int, int]:

    while start < end and text[start].isspace():
        start += 1

    while end > start and text[end - 1].isspace():
        end -= 1

    return start, end


def _iter_sentence_spans(text: str):

    boundaries = sorted({
        0,
        len(text),
        *(
            match.start()
            for match in BULLET_PATTERN.finditer(text)
        ),
    })

    nlp = get_sentencizer()

    for block_start, block_end in zip(
        boundaries,
        boundaries[1:],
    ):

        block = text[block_start:block_end]

        if not block.strip():
            continue

        doc = nlp(block)

        for sentence in doc.sents:

            start = block_start + sentence.start_char
            end = block_start + sentence.end_char

            start, end = _trim_span(text, start, end)

            if start < end:
                yield start, end


def extract_source_claims(
    context: EvidenceContext,
) -> SourceClaimExtractionResult:

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    if not isinstance(context.items, tuple):
        raise TypeError("Evidence items must be a tuple.")

    if len(context.items) > MAX_CONTEXT_ITEMS:
        raise ValueError("Too many evidence items.")

    seen_evidence_ids = set()
    total_characters = 0

    for item in context.items:

        if not isinstance(item, EvidenceItem):
            raise TypeError("Invalid evidence item.")

        if not isinstance(item.text, str):
            raise TypeError("Invalid evidence text.")

        if not item.text.strip():
            raise ValueError("Evidence text cannot be blank.")

        if item.evidence_id in seen_evidence_ids:
            raise ValueError("Duplicate evidence ID.")

        seen_evidence_ids.add(item.evidence_id)

        total_characters += len(item.text)

    if total_characters > MAX_CONTEXT_CHARACTERS:
        raise ValueError("Evidence context exceeds limit.")

    if total_characters != context.total_characters:
        raise ValueError("Evidence character count mismatch.")

    if not context.items:

        return SourceClaimExtractionResult(
            claims=(),
            omitted_claims=0,
        )

    grouped_candidates = {}
    omitted = 0

    for item in context.items:

        queue = grouped_candidates.setdefault(
            item.document_id,
            deque(),
        )

        for start, end in _iter_sentence_spans(item.text):

            sentence = item.text[start:end]

            if len(sentence) > MAX_CLAIM_LENGTH:
                omitted += 1
                continue

            # Questions are not treated as factual claims.
            if sentence.rstrip("\"'”’").endswith("?"):
                omitted += 1
                continue

            queue.append(
                _Candidate(
                    evidence_id=item.evidence_id,
                    document_id=item.document_id,
                    text=sentence,
                    start_char=start,
                    end_char=end,
                )
            )

    claims = []

    # Balanced, deterministic round-robin selection.
    queues = deque(
        queue
        for queue in grouped_candidates.values()
        if queue
    )

    while queues and len(claims) < MAX_SOURCE_CLAIMS:

        queue = queues.popleft()
        candidate = queue.popleft()

        claims.append(
            SourceClaim(
                claim_id=f"C{len(claims) + 1}",
                evidence_id=candidate.evidence_id,
                document_id=candidate.document_id,
                text=candidate.text,
                start_char=candidate.start_char,
                end_char=candidate.end_char,
            )
        )

        if queue:
            queues.append(queue)

    omitted += sum(len(queue) for queue in queues)

    result = SourceClaimExtractionResult(
        claims=tuple(claims),
        omitted_claims=omitted,
    )

    validate_source_claims(
        result.claims,
        context,
    )

    return result

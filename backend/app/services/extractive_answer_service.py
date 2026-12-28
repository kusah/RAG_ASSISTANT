
import math
import re

from dataclasses import dataclass

import numpy as np
import torch

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.services.evidence_context_service import (
    EvidenceContext,
)

from app.services.reranking_service import (
    get_reranker_model,
)

from app.services.citation_validation_service import (
    validate_citations,
)
from app.services.source_claim_extraction_service import (
    get_sentencizer,
)


LIST_ITEM_PATTERN = re.compile(
    r"(?m)^[ \t]*"
    r"(?:[-*\u2022\u25aa\u2023]|\d{1,3}[.)])"
    r"[ \t]+(?=\S)"
)

MAX_QUERY_LENGTH = 4000
MAX_SENTENCE_LENGTH = 1000
MAX_SENTENCE_CANDIDATES = 100

DEFAULT_MAX_CLAIMS = 3
DEFAULT_MIN_SCORE = 0.0
DEFAULT_BATCH_SIZE = 1


@dataclass(frozen=True)
class SentenceCandidate:

    text: str
    evidence_ids: tuple[str, ...]


class ExtractiveAnswerError(RuntimeError):
    """Raised when extractive inference fails."""


def split_sentences(text: str) -> list[str]:

    if not isinstance(text, str):

        raise TypeError(
            "Evidence text must be a string."
        )

    if not text.strip():
        return []

    # Separate explicit list items without treating
    # ordinary PDF line wraps as sentence boundaries.

    blocks = []

    start = 0

    for match in LIST_ITEM_PATTERN.finditer(text):

        block = text[start:match.start()]

        if block.strip():
            blocks.append(block)

        # Exclude list markers from candidate text.
        start = match.end()

    final_block = text[start:]

    if final_block.strip():
        blocks.append(final_block)

    nlp = get_sentencizer()

    sentences = []

    for block in blocks:

        doc = nlp(block)

        for sentence in doc.sents:

            candidate = block[
                sentence.start_char:sentence.end_char
            ].strip()

            if not candidate:
                continue

            # Questions are not factual answer claims.
            if candidate.rstrip("\"'”’").endswith("?"):
                continue

            # Skip headings and incomplete introductions.
            if candidate.endswith(":"):
                continue

            sentences.append(candidate)

    return sentences


def collect_sentence_candidates(
    context: EvidenceContext,
) -> list[SentenceCandidate]:

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    candidates = {}

    for item in context.items:

        for sentence in split_sentences(item.text):

            if len(sentence) > MAX_SENTENCE_LENGTH:
                continue

            # Deduplicate without modifying source text.

            normalized = " ".join(
                sentence.split()
            ).casefold()

            if normalized not in candidates:

                if len(candidates) >= MAX_SENTENCE_CANDIDATES:
                    continue

                candidates[normalized] = {
                    "text": sentence,
                    "evidence_ids": [],
                }

            entry = candidates[normalized]

            # Only merge citations for exact matching text.

            if entry["text"] == sentence:

                if item.evidence_id not in entry["evidence_ids"]:

                    entry["evidence_ids"].append(
                        item.evidence_id
                    )

    return [
        SentenceCandidate(
            text=entry["text"],
            evidence_ids=tuple(entry["evidence_ids"]),
        )
        for entry in candidates.values()
    ]


def score_sentences(
    query: str,
    candidates: list[SentenceCandidate],
) -> np.ndarray:

    if not candidates:
        return np.empty(0, dtype=np.float64)

    pairs = [
        (query, candidate.text)
        for candidate in candidates
    ]

    try:

        model = get_reranker_model()

        with torch.inference_mode():

            scores = model.predict(
                pairs,
                batch_size=DEFAULT_BATCH_SIZE,
                show_progress_bar=False,
            )

        scores = np.asarray(
            scores,
            dtype=np.float64,
        )

    except Exception:

        raise ExtractiveAnswerError(
            "Extractive relevance inference failed."
        ) from None

    if scores.shape != (len(candidates),):

        raise ExtractiveAnswerError(
            "Unexpected sentence score shape."
        )

    if not np.isfinite(scores).all():

        raise ExtractiveAnswerError(
            "Non-finite sentence relevance scores."
        )

    return scores


def generate_extractive_answer(
    query: str,
    context: EvidenceContext,
    max_claims: int = DEFAULT_MAX_CLAIMS,
    min_score: float = DEFAULT_MIN_SCORE,
) -> GeneratedAnswer:

    # Step 1: Validate input.

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    if len(query) > MAX_QUERY_LENGTH:
        raise ValueError("Query is too long.")

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    if (
        type(max_claims) is not int
        or not 1 <= max_claims <= 20
    ):
        raise ValueError("Invalid maximum claim count.")

    if (
        isinstance(min_score, bool)
        or not isinstance(min_score, (int, float))
        or not math.isfinite(min_score)
    ):
        raise ValueError("Invalid relevance threshold.")

    # Step 2: Handle empty evidence.

    if not context.items:

        return GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

    # Step 3: Extract candidate sentences.

    candidates = collect_sentence_candidates(
        context
    )

    if not candidates:

        return GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

    # Step 4: Score relevance using the cached model.

    scores = score_sentences(
        query=query,
        candidates=candidates,
    )

    # Step 5: Rank sentences deterministically.

    ranked_indices = sorted(
        range(len(candidates)),
        key=lambda index: (
            -float(scores[index]),
            index,
        ),
    )

    # Step 6: Select relevant sentences.

    claims = []

    for index in ranked_indices:

        if scores[index] < min_score:
            continue

        candidate = candidates[index]

        claims.append(
            AnswerClaim(
                claim=candidate.text,
                evidence_ids=list(
                    candidate.evidence_ids
                ),
            )
        )

        if len(claims) >= max_claims:
            break

    # Step 7: Abstain when nothing qualifies.

    if not claims:

        return GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

    # Step 8: Build the structured answer.

    answer = GeneratedAnswer(
        status="answered",
        claims=claims,
    )

    # Step 9: Validate citation integrity.

    validate_citations(
        answer=answer,
        context=context,
    )

    return answer

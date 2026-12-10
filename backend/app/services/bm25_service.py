import re
import unicodedata

from dataclasses import dataclass

import numpy as np

from rank_bm25 import BM25Okapi


DEFAULT_K1 = 1.5
DEFAULT_B = 0.75
MAX_TOP_K = 100


@dataclass(frozen=True)
class BM25Result:
    chunk_id: str
    text: str
    score: float
    rank: int


def tokenize_text(text: str) -> list[str]:

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    normalized = unicodedata.normalize(
        "NFKC",
        text,
    ).casefold()

    normalized = re.sub(
        r"[\u200b-\u200d\ufeff]",
        "",
        normalized,
    )

    tokens = re.findall(
        r"[^\W_]+(?:[+#]+)?",
        normalized,
        flags=re.UNICODE,
    )

    return tokens


def search_bm25(
    query: str,
    chunk_ids: list[str],
    chunks: list[str],
    top_k: int = 10,
) -> list[BM25Result]:

    if not isinstance(query, str):
        raise TypeError("Query must be a string.")

    if not query.strip():
        raise ValueError("Query cannot be empty.")

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise ValueError(
            "Top K must be a positive integer."
        )

    if top_k > MAX_TOP_K:
        raise ValueError(
            f"Top K cannot exceed {MAX_TOP_K}."
        )

    if not isinstance(chunk_ids, list):
        raise TypeError("Chunk IDs must be a list.")

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list.")

    if len(chunk_ids) != len(chunks):
        raise ValueError(
            "Chunk IDs and chunks must have equal lengths."
        )

    if any(
        not isinstance(chunk_id, str)
        or not chunk_id.strip()
        for chunk_id in chunk_ids
    ):
        raise ValueError("Invalid chunk ID.")

    if len(set(chunk_ids)) != len(chunk_ids):
        raise ValueError("Duplicate chunk IDs.")

    if any(
        not isinstance(chunk, str)
        or not chunk.strip()
        for chunk in chunks
    ):
        raise ValueError("Invalid chunk text.")

    if not chunks:
        return []

    query_tokens = tokenize_text(query)

    if not query_tokens:
        return []

    tokenized_chunks = [
        tokenize_text(chunk)
        for chunk in chunks
    ]

    if not any(tokenized_chunks):
        return []

    bm25 = BM25Okapi(
        tokenized_chunks,
        k1=DEFAULT_K1,
        b=DEFAULT_B,
    )

    scores = np.asarray(
        bm25.get_scores(query_tokens),
        dtype=np.float64,
    )

    if not np.isfinite(scores).all():
        raise RuntimeError(
            "BM25 generated non-finite scores."
        )

    query_token_set = set(query_tokens)

    matching_indices = [
        index
        for index, tokens in enumerate(tokenized_chunks)
        if query_token_set.intersection(tokens)
    ]

    ranked_indices = sorted(
        matching_indices,
        key=lambda index: (
            -scores[index],
            chunk_ids[index],
        ),
    )[:top_k]

    return [
        BM25Result(
            chunk_id=chunk_ids[index],
            text=chunks[index],
            score=float(scores[index]),
            rank=rank,
        )
        for rank, index in enumerate(
            ranked_indices,
            start=1,
        )
    ]
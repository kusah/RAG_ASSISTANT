from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
DEFAULT_BATCH_SIZE = 32


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """Load and cache the embedding model."""

    return SentenceTransformer(
        MODEL_NAME,
        device="cpu",
    )


def generate_embeddings(
    chunks: list[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> np.ndarray:
    """Generate validated, normalized text embeddings."""

    if not isinstance(chunks, list):
        raise TypeError("Chunks must be a list of strings.")

    if not chunks:
        raise ValueError("Chunks cannot be empty.")

    if any(not isinstance(chunk, str) for chunk in chunks):
        raise TypeError("Every chunk must be a string.")

    if any(not chunk.strip() for chunk in chunks):
        raise ValueError("Chunks cannot contain empty text.")

    if (
        not isinstance(batch_size, int)
        or isinstance(batch_size, bool)
        or batch_size <= 0
    ):
        raise ValueError("Batch size must be a positive integer.")

    model = get_embedding_model()

    embeddings = model.encode(
        chunks,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(chunks),
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise RuntimeError(
            f"Unexpected embedding shape: "
            f"{embeddings.shape}. "
            f"Expected: {expected_shape}."
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError(
            "Embeddings contain non-finite values."
        )

    return embeddings
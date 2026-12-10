def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[str]:
    """Split text into overlapping, non-empty chunks."""

    if not isinstance(text, str):
        raise TypeError("Text must be a string.")

    if (
        not isinstance(chunk_size, int)
        or isinstance(chunk_size, bool)
        or chunk_size <= 0
    ):
        raise ValueError(
            "Chunk size must be a positive integer."
        )

    if (
        not isinstance(overlap, int)
        or isinstance(overlap, bool)
        or overlap < 0
    ):
        raise ValueError(
            "Overlap must be a non-negative integer."
        )

    if overlap >= chunk_size:
        raise ValueError(
            "Overlap must be smaller than chunk size."
        )

    if not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(
            start + chunk_size,
            text_length,
        )

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end == text_length:
            break

        start += chunk_size - overlap

    return chunks
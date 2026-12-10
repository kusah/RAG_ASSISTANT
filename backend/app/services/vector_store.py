import re
from uuid import UUID

import chromadb
import numpy as np

from app.services.page_chunking_service import DocumentChunk

COLLECTION_NAME = "veritasrag_documents_v1"
EMBEDDING_DIMENSION = 384

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name=COLLECTION_NAME,
    configuration={
        "hnsw": {
            "space": "cosine"
        }
    },
)

def validate_positive_integer(value, field_name):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value <= 0
    ):
        raise ValueError(
            f"{field_name} must be a positive integer."
        )

def validate_non_negative_integer(value, field_name):
    if (
        not isinstance(value, int)
        or isinstance(value, bool)
        or value < 0
    ):
        raise ValueError(
            f"{field_name} must be a non-negative integer."
        )

def validate_ingestion_id(ingestion_id: str):
    if not isinstance(ingestion_id, str):
        raise ValueError("Invalid ingestion ID.")

    try:
        parsed = UUID(ingestion_id)
    except ValueError as exc:
        raise ValueError("Invalid ingestion ID.") from exc

    if parsed.hex != ingestion_id:
        raise ValueError(
            "Ingestion ID must be a canonical UUID hex string."
        )

def add_chunks(
    chunks: list[str],
    embeddings,
    document_id: int,
    user_id: int,
    sha256_hash: str,
    ingestion_id: str,
    page_metadata: list[DocumentChunk] | None = None,
) -> list[str]:

    validate_positive_integer(document_id, "Document ID")
    validate_positive_integer(user_id, "User ID")
    validate_ingestion_id(ingestion_id)

    if not isinstance(sha256_hash, str) or not re.fullmatch(
        r"[0-9a-fA-F]{64}",
        sha256_hash,
    ):
        raise ValueError("Invalid SHA-256 hash.")

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Chunks cannot be empty.")

    if any(
        not isinstance(chunk, str) or not chunk.strip()
        for chunk in chunks
    ):
        raise ValueError("Invalid chunk content.")

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    expected_shape = (
        len(chunks),
        EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise ValueError(
            f"Expected embedding shape {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(embeddings, axis=1)

    if not np.allclose(norms, 1.0, atol=1e-5):
        raise ValueError(
            "Embeddings must be normalized."
        )

    if page_metadata is not None:

        if not isinstance(page_metadata, list):
            raise TypeError(
                "Page metadata must be a list."
            )

        if len(page_metadata) != len(chunks):
            raise ValueError(
                "Page metadata count must match chunk count."
            )

        previous_page = 0
        expected_page_index = 0

        for i, metadata in enumerate(page_metadata):

            if not isinstance(metadata, DocumentChunk):
                raise TypeError(
                    "Invalid page metadata instance."
                )

            validate_positive_integer(
                metadata.page_number,
                "Page number",
            )

            validate_non_negative_integer(
                metadata.chunk_index,
                "Chunk index",
            )

            validate_non_negative_integer(
                metadata.page_chunk_index,
                "Page chunk index",
            )

            if metadata.chunk_index != i:
                raise ValueError(
                    "Global chunk index mismatch."
                )

            if metadata.text != chunks[i]:
                raise ValueError(
                    "Chunk text and metadata text mismatch."
                )

            if metadata.page_number < previous_page:
                raise ValueError(
                    "Page numbers must be ordered."
                )

            if metadata.page_number != previous_page:
                expected_page_index = 0

            if metadata.page_chunk_index != expected_page_index:
                raise ValueError(
                    "Invalid page chunk index sequence."
                )

            previous_page = metadata.page_number
            expected_page_index += 1

    ids = [
        f"{ingestion_id}_{i}"
        for i in range(len(chunks))
    ]

    metadatas = []

    for i in range(len(chunks)):

        metadata = {
            "user_id": user_id,
            "document_id": document_id,
            "chunk_index": i,
            "sha256_hash": sha256_hash.lower(),
            "ingestion_id": ingestion_id,
            "has_page_metadata": page_metadata is not None,
        }

        if page_metadata is not None:

            metadata["page_number"] = (
                page_metadata[i].page_number
            )

            metadata["page_chunk_index"] = (
                page_metadata[i].page_chunk_index
            )

        metadatas.append(metadata)

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings.tolist(),
        metadatas=metadatas,
    )

    return ids

def delete_ingestion_chunks(
    user_id: int,
    ingestion_id: str,
) -> None:

    validate_positive_integer(user_id, "User ID")
    validate_ingestion_id(ingestion_id)

    collection.delete(
        where={
            "$and": [
                {"user_id": user_id},
                {"ingestion_id": ingestion_id},
            ]
        }
    )

def delete_document_chunks(
    user_id: int,
    document_id: int,
) -> None:

    validate_positive_integer(user_id, "User ID")
    validate_positive_integer(document_id, "Document ID")

    collection.delete(
        where={
            "$and": [
                {"user_id": user_id},
                {"document_id": document_id},
            ]
        }
    )
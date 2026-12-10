import hashlib
import hmac
import re
from pathlib import Path


HASH_CHUNK_SIZE = 1024 * 1024  # 1 MB


def calculate_sha256(file_path: str | Path) -> str:
    """Calculate the SHA-256 fingerprint of a file."""

    path = Path(file_path)
    sha256 = hashlib.sha256()

    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_SIZE):
            sha256.update(chunk)

    return sha256.hexdigest()


def verify_file_integrity(
    file_path: str | Path,
    expected_hash: str,
) -> bool:
    """Verify a file against its previously recorded hash."""

    if not isinstance(expected_hash, str):
        raise ValueError("Expected hash must be a string.")

    if not re.fullmatch(r"[0-9a-fA-F]{64}", expected_hash):
        raise ValueError("Invalid SHA-256 hash format.")

    actual_hash = calculate_sha256(file_path)

    return hmac.compare_digest(
        actual_hash,
        expected_hash.lower(),
    )
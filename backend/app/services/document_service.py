import hashlib
import uuid

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from app.config import settings


UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB


class DocumentStorageError(ValueError):
    """Base exception for document storage errors."""


class FileSizeLimitError(DocumentStorageError):
    """Raised when the upload exceeds the size limit."""


class EmptyFileError(DocumentStorageError):
    """Raised when an uploaded file is empty."""


@dataclass(frozen=True)
class StoredDocument:
    file_path: Path
    file_size: int
    sha256_hash: str


def save_uploaded_document(
    file: BinaryIO,
) -> StoredDocument:
    """Save an uploaded file with size and integrity checks."""

    upload_dir = Path(settings.UPLOAD_DIR)

    upload_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    unique_filename = f"{uuid.uuid4().hex}.pdf"

    file_path = upload_dir / unique_filename

    sha256 = hashlib.sha256()

    total_size = 0
    max_size = settings.MAX_UPLOAD_SIZE_BYTES

    file_created = False

    try:
        with file_path.open("xb") as destination:

            file_created = True

            while True:

                chunk = file.read(UPLOAD_CHUNK_SIZE)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > max_size:
                    raise FileSizeLimitError(
                        f"File exceeds the maximum allowed "
                        f"size of {settings.MAX_UPLOAD_SIZE_MB} MiB."
                    )

                sha256.update(chunk)

                destination.write(chunk)

            if total_size == 0:
                raise EmptyFileError(
                    "Empty files are not allowed."
                )

    except BaseException:

        if file_created:
            file_path.unlink(missing_ok=True)

        raise

    return StoredDocument(
        file_path=file_path,
        file_size=total_size,
        sha256_hash=sha256.hexdigest(),
    )
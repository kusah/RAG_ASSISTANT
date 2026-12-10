from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.config import settings


class PDFValidationError(ValueError):
    """Raised when a PDF fails validation."""


@dataclass(frozen=True)
class PDFMetadata:
    file_size: int
    page_count: int
    mime_type: str


def validate_pdf(file_path: str | Path) -> PDFMetadata:
    """Validate PDF content and return document metadata."""

    path = Path(file_path)

    # 1. Check file existence
    if not path.is_file():
        raise PDFValidationError("PDF file does not exist.")

    # 2. Validate file size
    file_size = path.stat().st_size

    if file_size == 0:
        raise PDFValidationError("Empty files are not allowed.")

    if file_size > settings.MAX_UPLOAD_SIZE_BYTES:
        raise PDFValidationError(
            f"File exceeds the maximum allowed size of "
            f"{settings.MAX_UPLOAD_SIZE_MB} MiB."
        )

    # 3. Validate PDF signature
    with path.open("rb") as file:
        signature = file.read(5)

    if signature != b"%PDF-":
        raise PDFValidationError(
            "Invalid PDF file signature."
        )

    # 4. Validate PDF structure
    try:
        pdf_bytes = path.read_bytes()

        with pymupdf.open(
            stream=pdf_bytes,
            filetype="pdf",
        ) as document:

            if not document.is_pdf:
                raise PDFValidationError(
                    "Uploaded file is not a valid PDF."
                )

            # 5. Reject password-protected PDFs
            if document.needs_pass or document.is_encrypted:
                raise PDFValidationError(
                    "Password-protected PDFs are not supported."
                )

            # 6. Reject repaired or malformed PDFs
            if document.is_repaired:
                raise PDFValidationError(
                    "Malformed or corrupted PDF detected."
                )

            # 7. Validate page count
            page_count = document.page_count

            if page_count <= 0:
                raise PDFValidationError(
                    "PDF contains no pages."
                )

            if page_count > settings.MAX_PDF_PAGES:
                raise PDFValidationError(
                    f"PDF exceeds the maximum allowed "
                    f"{settings.MAX_PDF_PAGES} pages."
                )

            # 8. Verify extractable text
            has_text = False

            for page in document:
                if page.get_text("text").strip():
                    has_text = True
                    break

            if not has_text:
                raise PDFValidationError(
                    "PDF contains no extractable text."
                )

    except PDFValidationError:
        raise

    except Exception as exc:
        raise PDFValidationError(
            "Unable to parse PDF document."
        ) from exc

    return PDFMetadata(
        file_size=file_size,
        page_count=page_count,
        mime_type="application/pdf",
    )
from dataclasses import dataclass
from pathlib import Path

import pymupdf


class PDFExtractionError(ValueError):
    """Raised when PDF text extraction fails."""


@dataclass(frozen=True)
class PDFPage:
    page_number: int
    text: str


def extract_pages_from_pdf(
    file_path: str | Path,
) -> list[PDFPage]:
    """Extract text while preserving page boundaries."""

    path = Path(file_path)

    if not path.is_file():
        raise PDFExtractionError("PDF file does not exist.")

    pages = []

    try:
        with pymupdf.open(str(path)) as document:

            if not document.is_pdf:
                raise PDFExtractionError(
                    "Invalid PDF document."
                )

            if document.needs_pass or document.is_encrypted:
                raise PDFExtractionError(
                    "Password-protected PDFs are not supported."
                )

            if document.is_repaired:
                raise PDFExtractionError(
                    "Malformed PDF document."
                )

            if document.page_count == 0:
                raise PDFExtractionError(
                    "PDF contains no pages."
                )

            for index, page in enumerate(document):

                text = page.get_text(
                    "text",
                    sort=True,
                ).strip()

                pages.append(
                    PDFPage(
                        page_number=index + 1,
                        text=text,
                    )
                )

    except PDFExtractionError:
        raise

    except Exception as exc:
        raise PDFExtractionError(
            "Unable to extract PDF text."
        ) from exc

    if not any(page.text for page in pages):
        raise PDFExtractionError(
            "PDF contains no extractable text."
        )

    return pages


def extract_text_from_pdf(
    file_path: str | Path,
) -> str:
    """Extract combined text for backward compatibility."""

    pages = extract_pages_from_pdf(file_path)

    return "\n\n".join(
        page.text for page in pages
    )
from dataclasses import dataclass

from app.services.pdf_service import PDFPage
from app.services.chunking_service import chunk_text


@dataclass(frozen=True)
class DocumentChunk:
    text: str
    page_number: int
    chunk_index: int
    page_chunk_index: int


def chunk_document_pages(
    pages: list[PDFPage],
    chunk_size: int = 1000,
    overlap: int = 200,
) -> list[DocumentChunk]:
    """Generate chunks while preserving page provenance."""

    if not isinstance(pages, list):
        raise TypeError("Pages must be a list.")

    # Validate chunking parameters even for empty documents.
    chunk_text(
        "",
        chunk_size=chunk_size,
        overlap=overlap,
    )

    chunks = []
    previous_page_number = 0

    for page in pages:

        if not isinstance(page, PDFPage):
            raise TypeError(
                "Every page must be a PDFPage instance."
            )

        if (
            not isinstance(page.page_number, int)
            or isinstance(page.page_number, bool)
            or page.page_number <= 0
        ):
            raise ValueError("Invalid page number.")

        if page.page_number <= previous_page_number:
            raise ValueError(
                "Page numbers must be strictly increasing."
            )

        previous_page_number = page.page_number

        page_chunks = chunk_text(
            text=page.text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for page_chunk_index, text in enumerate(page_chunks):

            chunks.append(
                DocumentChunk(
                    text=text,
                    page_number=page.page_number,
                    chunk_index=len(chunks),
                    page_chunk_index=page_chunk_index,
                )
            )

    return chunks
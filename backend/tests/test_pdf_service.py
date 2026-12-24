import tempfile
import unittest
from pathlib import Path
from dataclasses import FrozenInstanceError
from unittest.mock import patch

import pymupdf

from app.config import settings
from app.services.pdf_service import (
    PDFPage,
    PDFExtractionError,
    extract_pages_from_pdf,
    extract_text_from_pdf,
)
from app.services.pdf_validation_service import (
    validate_pdf,
    PDFMetadata,
    PDFValidationError,
)


class TestPDFExtractionService(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        self.addCleanup(self.temp_dir.cleanup)

    def create_pdf(
        self,
        pages,
        filename="test.pdf",
        encrypted=False,
    ):
        path = self.directory / filename

        with pymupdf.open() as document:

            for text in pages:
                page = document.new_page()

                if text:
                    page.insert_text((72, 72), text)

            if encrypted:
                document.save(
                    str(path),
                    encryption=pymupdf.PDF_ENCRYPT_AES_256,
                    owner_pw="OwnerPassword123",
                    user_pw="UserPassword123",
                )
            else:
                document.save(str(path))

        return path

    def test_single_page_extraction(self):
        path = self.create_pdf(["Hello VeritasRAG"])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(len(pages), 1)
        self.assertEqual(
            pages[0].text,
            "Hello VeritasRAG",
        )

    def test_multiple_page_extraction(self):
        path = self.create_pdf([
            "First page",
            "Second page",
            "Third page",
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(len(pages), 3)

    def test_page_numbering(self):
        path = self.create_pdf([
            "Page one",
            "Page two",
            "Page three",
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(
            [page.page_number for page in pages],
            [1, 2, 3],
        )

    def test_page_content_order(self):
        path = self.create_pdf([
            "Introduction",
            "Methodology",
            "Conclusion",
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(
            [page.text for page in pages],
            [
                "Introduction",
                "Methodology",
                "Conclusion",
            ],
        )

    def test_blank_page_preserved(self):
        path = self.create_pdf([
            "First page",
            "",
            "Third page",
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(len(pages), 3)
        self.assertEqual(pages[1].page_number, 2)
        self.assertEqual(pages[1].text, "")
        self.assertEqual(pages[2].page_number, 3)

    def test_all_blank_pages_rejected(self):
        path = self.create_pdf(["", ""])

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_missing_file_rejected(self):
        path = self.directory / "missing.pdf"

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_empty_file_rejected(self):
        path = self.directory / "empty.pdf"
        path.write_bytes(b"")

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_fake_pdf_rejected(self):
        path = self.directory / "fake.pdf"
        path.write_text("This is not a PDF.")

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_corrupted_pdf_rejected(self):
        path = self.directory / "corrupted.pdf"
        path.write_bytes(b"%PDF-1.7\nInvalid content")

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_encrypted_pdf_rejected(self):
        path = self.create_pdf(
            ["Confidential document"],
            encrypted=True,
        )

        with self.assertRaises(PDFExtractionError):
            extract_pages_from_pdf(path)

    def test_backward_compatible_extraction(self):
        path = self.create_pdf([
            "First page",
            "Second page",
        ])

        text = extract_text_from_pdf(path)

        self.assertEqual(
            text,
            "First page\n\nSecond page",
        )

    def test_string_path_supported(self):
        path = self.create_pdf(["Test document"])

        pages = extract_pages_from_pdf(str(path))

        self.assertEqual(len(pages), 1)

    def test_path_object_supported(self):
        path = self.create_pdf(["Test document"])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(len(pages), 1)

    def test_page_dataclass_type(self):
        path = self.create_pdf(["Test document"])

        pages = extract_pages_from_pdf(path)

        self.assertIsInstance(pages[0], PDFPage)

    def test_page_dataclass_immutable(self):
        page = PDFPage(
            page_number=1,
            text="Original text",
        )

        with self.assertRaises(FrozenInstanceError):
            page.text = "Modified text"

    def test_resource_closure(self):
        path = self.create_pdf(["Test document"])

        extract_pages_from_pdf(path)

        path.unlink()

        self.assertFalse(path.exists())

    def test_repeated_extraction_consistency(self):
        path = self.create_pdf([
            "First page",
            "Second page",
        ])

        first = extract_pages_from_pdf(path)
        second = extract_pages_from_pdf(path)

        self.assertEqual(first, second)

    def test_whitespace_trimmed(self):
        path = self.create_pdf([
            "   Hello VeritasRAG   "
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(
            pages[0].text,
            "Hello VeritasRAG",
        )

    def test_large_page_count(self):
        path = self.create_pdf([
            f"Content of page {i}"
            for i in range(1, 51)
        ])

        pages = extract_pages_from_pdf(path)

        self.assertEqual(len(pages), 50)
        self.assertEqual(pages[-1].page_number, 50)
        self.assertEqual(
            pages[-1].text,
            "Content of page 50",
        )


class TestPDFValidationService(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def create_pdf(
        self,
        filename="valid.pdf",
        pages=1,
        include_text=True,
        encrypted=False,
    ):
        path = self.directory / filename

        with pymupdf.open() as document:

            for i in range(pages):
                page = document.new_page()

                if include_text:
                    page.insert_text(
                        (72, 72),
                        f"VeritasRAG test page {i + 1}",
                    )

            if encrypted:
                document.save(
                    str(path),
                    encryption=pymupdf.PDF_ENCRYPT_AES_256,
                    owner_pw="OwnerPassword123",
                    user_pw="UserPassword123",
                )
            else:
                document.save(str(path))

        return path

    def test_valid_pdf(self):
        path = self.create_pdf()

        metadata = validate_pdf(path)

        self.assertIsInstance(metadata, PDFMetadata)
        self.assertEqual(metadata.page_count, 1)

    def test_correct_file_size(self):
        path = self.create_pdf()

        metadata = validate_pdf(path)

        self.assertEqual(
            metadata.file_size,
            path.stat().st_size,
        )

    def test_correct_mime_type(self):
        path = self.create_pdf()

        metadata = validate_pdf(path)

        self.assertEqual(
            metadata.mime_type,
            "application/pdf",
        )

    def test_multiple_pages(self):
        path = self.create_pdf(pages=5)

        metadata = validate_pdf(path)

        self.assertEqual(metadata.page_count, 5)

    def test_missing_file(self):
        path = self.directory / "missing.pdf"

        with self.assertRaisesRegex(
            PDFValidationError,
            "does not exist",
        ):
            validate_pdf(path)

    def test_empty_file(self):
        path = self.directory / "empty.pdf"
        path.write_bytes(b"")

        with self.assertRaisesRegex(
            PDFValidationError,
            "Empty files",
        ):
            validate_pdf(path)

    def test_fake_pdf(self):
        path = self.directory / "fake.pdf"
        path.write_bytes(b"This is not a PDF document.")

        with self.assertRaisesRegex(
            PDFValidationError,
            "Invalid PDF file signature",
        ):
            validate_pdf(path)

    def test_corrupted_pdf(self):
        path = self.directory / "corrupted.pdf"
        path.write_bytes(
            b"%PDF-1.7\nInvalid corrupted content"
        )

        with self.assertRaises(PDFValidationError):
            validate_pdf(path)

    def test_password_protected_pdf(self):
        path = self.create_pdf(
            filename="encrypted.pdf",
            encrypted=True,
        )

        with self.assertRaisesRegex(
            PDFValidationError,
            "Password-protected",
        ):
            validate_pdf(path)

    def test_pdf_without_text(self):
        path = self.create_pdf(
            filename="blank.pdf",
            include_text=False,
        )

        with self.assertRaisesRegex(
            PDFValidationError,
            "no extractable text",
        ):
            validate_pdf(path)

    def test_oversized_file(self):
        path = self.directory / "oversized.pdf"

        with patch.object(settings, "MAX_UPLOAD_SIZE_MB", 1):
            with path.open("wb") as file:
                file.write(b"%PDF-")
                file.truncate(
                    settings.MAX_UPLOAD_SIZE_BYTES + 1
                )

            with self.assertRaisesRegex(
                PDFValidationError,
                "maximum allowed size",
            ):
                validate_pdf(path)

    def test_page_limit_exceeded(self):
        path = self.create_pdf(pages=3)

        with patch.object(settings, "MAX_PDF_PAGES", 2):

            with self.assertRaisesRegex(
                PDFValidationError,
                "maximum allowed",
            ):
                validate_pdf(path)

    def test_page_limit_boundary(self):
        path = self.create_pdf(pages=3)

        with patch.object(settings, "MAX_PDF_PAGES", 3):

            metadata = validate_pdf(path)

            self.assertEqual(metadata.page_count, 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)

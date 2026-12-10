import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pymupdf

from app.config import settings
from app.services.pdf_validation_service import (
    validate_pdf,
    PDFMetadata,
    PDFValidationError,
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
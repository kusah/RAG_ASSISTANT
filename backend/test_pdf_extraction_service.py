import unittest
import tempfile
from pathlib import Path
from dataclasses import FrozenInstanceError

import pymupdf

from app.services.pdf_service import (
    PDFPage,
    PDFExtractionError,
    extract_pages_from_pdf,
    extract_text_from_pdf,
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
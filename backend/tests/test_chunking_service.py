import unittest
from dataclasses import FrozenInstanceError

from app.services.chunking_service import chunk_text
from app.services.pdf_service import PDFPage
from app.services.page_chunking_service import (
    DocumentChunk,
    chunk_document_pages,
)


class TestChunkingService(unittest.TestCase):

    def test_basic_chunking(self):
        result = chunk_text(
            "ABCDEFGHIJKLMNO",
            chunk_size=6,
            overlap=2,
        )

        self.assertEqual(
            result,
            ["ABCDEF", "EFGHIJ", "IJKLMN", "MNO"],
        )

    def test_empty_text(self):
        self.assertEqual(chunk_text(""), [])

    def test_whitespace_only_text(self):
        self.assertEqual(chunk_text("   \n\t"), [])

    def test_short_text(self):
        self.assertEqual(
            chunk_text("Hello"),
            ["Hello"],
        )

    def test_exact_chunk_size(self):
        self.assertEqual(
            chunk_text("ABCDEF", chunk_size=6, overlap=2),
            ["ABCDEF"],
        )

    def test_zero_overlap(self):
        result = chunk_text(
            "ABCDEFGHI",
            chunk_size=3,
            overlap=0,
        )

        self.assertEqual(
            result,
            ["ABC", "DEF", "GHI"],
        )

    def test_maximum_valid_overlap(self):
        result = chunk_text(
            "ABCDE",
            chunk_size=3,
            overlap=2,
        )

        self.assertEqual(
            result,
            ["ABC", "BCD", "CDE"],
        )

    def test_no_redundant_trailing_chunk(self):
        result = chunk_text(
            "ABCDEFGH",
            chunk_size=5,
            overlap=2,
        )

        self.assertEqual(
            result,
            ["ABCDE", "DEFGH"],
        )

    def test_zero_chunk_size_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", chunk_size=0)

    def test_negative_chunk_size_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", chunk_size=-1)

    def test_negative_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", overlap=-1)

    def test_equal_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text(
                "Hello",
                chunk_size=5,
                overlap=5,
            )

    def test_excessive_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text(
                "Hello",
                chunk_size=5,
                overlap=6,
            )

    def test_non_string_input_rejected(self):
        with self.assertRaises(TypeError):
            chunk_text(123)

    def test_none_input_rejected(self):
        with self.assertRaises(TypeError):
            chunk_text(None)

    def test_float_chunk_size_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", chunk_size=2.5)

    def test_boolean_chunk_size_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", chunk_size=True)

    def test_float_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", overlap=1.5)

    def test_boolean_overlap_rejected(self):
        with self.assertRaises(ValueError):
            chunk_text("Hello", overlap=True)

    def test_whitespace_chunks_filtered(self):
        result = chunk_text(
            "ABC      DEF",
            chunk_size=3,
            overlap=0,
        )

        self.assertEqual(result, ["ABC", "DEF"])

    def test_unicode_text(self):
        text = "नमस्ते दुनिया"

        result = chunk_text(
            text,
            chunk_size=100,
            overlap=0,
        )

        self.assertEqual(result, [text])

    def test_large_text(self):
        text = "A" * 100000

        result = chunk_text(
            text,
            chunk_size=1000,
            overlap=200,
        )

        self.assertEqual(len(result), 125)

        self.assertTrue(
            all(0 < len(chunk) <= 1000 for chunk in result)
        )

    def test_overlap_correctness(self):
        result = chunk_text(
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
            chunk_size=8,
            overlap=3,
        )

        for first, second in zip(result, result[1:]):
            self.assertEqual(
                first[-3:],
                second[:3],
            )

    def test_chunk_size_boundary(self):
        result = chunk_text(
            "ABCDEFGHIJK",
            chunk_size=4,
            overlap=1,
        )

        self.assertTrue(
            all(len(chunk) <= 4 for chunk in result)
        )


class TestPageChunkingService(unittest.TestCase):

    def test_single_page(self):
        pages = [PDFPage(1, "Hello VeritasRAG")]

        chunks = chunk_document_pages(pages)

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].text, "Hello VeritasRAG")

    def test_multiple_pages(self):
        pages = [
            PDFPage(1, "First page"),
            PDFPage(2, "Second page"),
        ]

        chunks = chunk_document_pages(pages)

        self.assertEqual(len(chunks), 2)

    def test_page_number_preserved(self):
        pages = [
            PDFPage(1, "First page"),
            PDFPage(3, "Third page"),
        ]

        chunks = chunk_document_pages(pages)

        self.assertEqual(
            [c.page_number for c in chunks],
            [1, 3],
        )

    def test_global_chunk_index(self):
        pages = [
            PDFPage(1, "ABCDEFGHIJ"),
            PDFPage(2, "KLMNOPQRST"),
        ]

        chunks = chunk_document_pages(
            pages, chunk_size=6, overlap=2
        )

        self.assertEqual(
            [c.chunk_index for c in chunks],
            [0, 1, 2, 3],
        )

    def test_page_chunk_index_reset(self):
        pages = [
            PDFPage(1, "ABCDEFGHIJ"),
            PDFPage(2, "KLMNOPQRST"),
        ]

        chunks = chunk_document_pages(
            pages, chunk_size=6, overlap=2
        )

        self.assertEqual(
            [c.page_chunk_index for c in chunks],
            [0, 1, 0, 1],
        )

    def test_blank_page_skipped(self):
        pages = [
            PDFPage(1, "First page"),
            PDFPage(2, ""),
            PDFPage(3, "Third page"),
        ]

        chunks = chunk_document_pages(pages)

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[1].page_number, 3)

    def test_whitespace_page_skipped(self):
        pages = [PDFPage(1, "   \n\t")]

        self.assertEqual(
            chunk_document_pages(pages), []
        )

    def test_empty_document(self):
        self.assertEqual(
            chunk_document_pages([]), []
        )

    def test_all_blank_pages(self):
        pages = [
            PDFPage(1, ""),
            PDFPage(2, "   "),
        ]

        self.assertEqual(
            chunk_document_pages(pages), []
        )

    def test_no_cross_page_chunks(self):
        pages = [
            PDFPage(1, "AAAAAA"),
            PDFPage(2, "BBBBBB"),
        ]

        chunks = chunk_document_pages(
            pages, chunk_size=4, overlap=2
        )

        for chunk in chunks:
            expected = (
                "A" if chunk.page_number == 1 else "B"
            )

            self.assertEqual(
                set(chunk.text), {expected}
            )

    def test_overlap_correctness(self):
        pages = [PDFPage(1, "ABCDEFGHIJ")]

        chunks = chunk_document_pages(
            pages, chunk_size=6, overlap=2
        )

        self.assertEqual(
            chunks[0].text[-2:],
            chunks[1].text[:2],
        )

    def test_chunk_size_limit(self):
        pages = [PDFPage(1, "A" * 10000)]

        chunks = chunk_document_pages(
            pages, chunk_size=1000, overlap=200
        )

        self.assertTrue(
            all(0 < len(c.text) <= 1000 for c in chunks)
        )

    def test_invalid_pages_type(self):
        with self.assertRaises(TypeError):
            chunk_document_pages("Invalid pages")

    def test_invalid_page_instance(self):
        with self.assertRaises(TypeError):
            chunk_document_pages(["Invalid page"])

    def test_zero_page_number(self):
        with self.assertRaises(ValueError):
            chunk_document_pages([
                PDFPage(0, "Invalid page")
            ])

    def test_negative_page_number(self):
        with self.assertRaises(ValueError):
            chunk_document_pages([
                PDFPage(-1, "Invalid page")
            ])

    def test_boolean_page_number(self):
        with self.assertRaises(ValueError):
            chunk_document_pages([
                PDFPage(True, "Invalid page")
            ])

    def test_duplicate_page_number(self):
        with self.assertRaises(ValueError):
            chunk_document_pages([
                PDFPage(1, "First"),
                PDFPage(1, "Duplicate"),
            ])

    def test_unordered_page_numbers(self):
        with self.assertRaises(ValueError):
            chunk_document_pages([
                PDFPage(2, "Second"),
                PDFPage(1, "First"),
            ])

    def test_invalid_chunk_size(self):
        with self.assertRaises(ValueError):
            chunk_document_pages(
                [PDFPage(1, "Hello")],
                chunk_size=0,
            )

    def test_invalid_overlap(self):
        with self.assertRaises(ValueError):
            chunk_document_pages(
                [PDFPage(1, "Hello")],
                chunk_size=5,
                overlap=5,
            )

    def test_invalid_parameters_empty_document(self):
        with self.assertRaises(ValueError):
            chunk_document_pages(
                [], chunk_size=0
            )

    def test_chunk_dataclass_type(self):
        chunks = chunk_document_pages([
            PDFPage(1, "Hello")
        ])

        self.assertIsInstance(
            chunks[0], DocumentChunk
        )

    def test_chunk_immutability(self):
        chunks = chunk_document_pages([
            PDFPage(1, "Hello")
        ])

        with self.assertRaises(FrozenInstanceError):
            chunks[0].text = "Modified"

    def test_deterministic_chunking(self):
        pages = [
            PDFPage(1, "ABCDEFGHIJ"),
            PDFPage(2, "KLMNOPQRST"),
        ]

        first = chunk_document_pages(
            pages, chunk_size=6, overlap=2
        )

        second = chunk_document_pages(
            pages, chunk_size=6, overlap=2
        )

        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main(verbosity=2)

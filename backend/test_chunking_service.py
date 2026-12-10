import unittest

from app.services.chunking_service import chunk_text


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


if __name__ == "__main__":
    unittest.main(verbosity=2)
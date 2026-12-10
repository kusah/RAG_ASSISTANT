import unittest
import math

from app.services.bm25_service import (
    tokenize_text,
    search_bm25,
    BM25Result,
)

class TestBM25Service(unittest.TestCase):

    def setUp(self):

        self.chunk_ids = [
            "chunk_0",
            "chunk_1",
            "chunk_2",
        ]

        self.chunks = [
            "AI internship roles and responsibilities",
            "Required technical skills Python machine learning",
            "Preferred candidate profile and eligibility",
        ]

    def search(self, **overrides):

        data = {
            "query": "required technical skills",
            "chunk_ids": self.chunk_ids,
            "chunks": self.chunks,
            "top_k": 10,
        }

        data.update(overrides)

        return search_bm25(**data)

    # Tokenization tests

    def test_basic_tokenization(self):

        self.assertEqual(
            tokenize_text("Python Machine Learning"),
            ["python", "machine", "learning"],
        )

    def test_case_insensitive_tokenization(self):

        self.assertEqual(
            tokenize_text("PYTHON Python python"),
            ["python", "python", "python"],
        )

    def test_punctuation_handling(self):

        self.assertEqual(
            tokenize_text("Python, SQL! AI/ML."),
            ["python", "sql", "ai", "ml"],
        )

    def test_technical_keywords(self):

        self.assertEqual(
            tokenize_text("C++ C# PyTorch"),
            ["c++", "c#", "pytorch"],
        )

    def test_unicode_normalization(self):

        self.assertEqual(
            tokenize_text("Ｐｙｔｈｏｎ"),
            ["python"],
        )

    def test_zero_width_character_removal(self):

        self.assertEqual(
            tokenize_text("Py\u200bthon"),
            ["python"],
        )

    def test_unicode_casefold(self):

        self.assertEqual(
            tokenize_text("Straße"),
            ["strasse"],
        )

    def test_empty_text(self):

        self.assertEqual(tokenize_text(""), [])

    def test_whitespace_text(self):

        self.assertEqual(tokenize_text("   \n\t"), [])

    def test_punctuation_only_text(self):

        self.assertEqual(tokenize_text("!?.,;"), [])

    def test_invalid_tokenization_input(self):

        with self.assertRaises(TypeError):
            tokenize_text(123)

    # Ranking tests

    def test_exact_keyword_ranking(self):

        results = self.search()

        self.assertGreater(len(results), 0)
        self.assertEqual(
            results[0].chunk_id,
            "chunk_1",
        )

    def test_result_type(self):

        results = self.search()

        self.assertIsInstance(
            results[0],
            BM25Result,
        )

    def test_result_text_preserved(self):

        results = self.search()

        self.assertEqual(
            results[0].text,
            self.chunks[1],
        )

    def test_rank_starts_at_one(self):

        results = self.search()

        self.assertEqual(results[0].rank, 1)

    def test_sequential_ranks(self):

        results = self.search(
            query="AI technical candidate"
        )

        self.assertEqual(
            [result.rank for result in results],
            list(range(1, len(results) + 1)),
        )

    def test_finite_scores(self):

        results = self.search()

        self.assertTrue(
            all(
                math.isfinite(result.score)
                for result in results
            )
        )

    def test_top_k_limit(self):

        results = self.search(
            query="AI technical candidate",
            top_k=1,
        )

        self.assertEqual(len(results), 1)

    def test_top_k_larger_than_corpus(self):

        results = self.search(top_k=100)

        self.assertLessEqual(
            len(results),
            len(self.chunks),
        )

    def test_case_insensitive_search(self):

        results = self.search(
            query="REQUIRED TECHNICAL SKILLS"
        )

        self.assertEqual(
            results[0].chunk_id,
            "chunk_1",
        )

    def test_deterministic_tie_breaking(self):

        results = self.search(
            query="python",
            chunk_ids=["chunk_b", "chunk_a"],
            chunks=["python", "python"],
        )

        self.assertEqual(
            [result.chunk_id for result in results],
            ["chunk_a", "chunk_b"],
        )

    def test_single_document_corpus(self):

        results = self.search(
            query="python",
            chunk_ids=["chunk_1"],
            chunks=["python programming"],
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(
            results[0].chunk_id,
            "chunk_1",
        )

    def test_zero_score_match_retained(self):

        results = self.search(
            query="python",
            chunk_ids=["a", "b"],
            chunks=["python", "java"],
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].chunk_id, "a")
        self.assertAlmostEqual(results[0].score, 0.0)

    # Empty and no-match cases

    def test_no_matching_keywords(self):

        results = self.search(
            query="blockchain cryptocurrency"
        )

        self.assertEqual(results, [])

    def test_empty_corpus(self):

        results = self.search(
            chunk_ids=[],
            chunks=[],
        )

        self.assertEqual(results, [])

    def test_punctuation_only_query(self):

        self.assertEqual(
            self.search(query="!?.,"),
            [],
        )

    def test_punctuation_only_corpus(self):

        results = self.search(
            chunk_ids=["chunk_1"],
            chunks=["!?.,;"],
        )

        self.assertEqual(results, [])

    # Input validation tests

    def test_empty_query_rejected(self):

        with self.assertRaises(ValueError):
            self.search(query="")

    def test_whitespace_query_rejected(self):

        with self.assertRaises(ValueError):
            self.search(query="   ")

    def test_invalid_query_type(self):

        with self.assertRaises(TypeError):
            self.search(query=123)

    def test_zero_top_k_rejected(self):

        with self.assertRaises(ValueError):
            self.search(top_k=0)

    def test_negative_top_k_rejected(self):

        with self.assertRaises(ValueError):
            self.search(top_k=-1)

    def test_boolean_top_k_rejected(self):

        with self.assertRaises(ValueError):
            self.search(top_k=True)

    def test_float_top_k_rejected(self):

        with self.assertRaises(ValueError):
            self.search(top_k=2.5)

    def test_excessive_top_k_rejected(self):

        with self.assertRaises(ValueError):
            self.search(top_k=101)

    def test_invalid_chunk_ids_type(self):

        with self.assertRaises(TypeError):
            self.search(chunk_ids="chunk_1")

    def test_invalid_chunks_type(self):

        with self.assertRaises(TypeError):
            self.search(chunks="python programming")

    def test_mismatched_lengths(self):

        with self.assertRaises(ValueError):
            self.search(chunk_ids=["chunk_1"])

    def test_duplicate_chunk_ids(self):

        with self.assertRaises(ValueError):
            self.search(
                chunk_ids=["a", "a", "b"]
            )

    def test_empty_chunk_id(self):

        with self.assertRaises(ValueError):
            self.search(
                chunk_ids=["a", "", "b"]
            )

    def test_invalid_chunk_id_type(self):

        with self.assertRaises(ValueError):
            self.search(
                chunk_ids=["a", 123, "b"]
            )

    def test_empty_chunk_text(self):

        with self.assertRaises(ValueError):
            self.search(
                chunks=["python", "", "java"]
            )

    def test_whitespace_chunk_text(self):

        with self.assertRaises(ValueError):
            self.search(
                chunks=["python", "   ", "java"]
            )

    def test_invalid_chunk_text_type(self):

        with self.assertRaises(ValueError):
            self.search(
                chunks=["python", 123, "java"]
            )

if __name__ == "__main__":
    unittest.main(verbosity=2)
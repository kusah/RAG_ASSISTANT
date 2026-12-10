import unittest
from math import isfinite

from app.services.rrf_service import (
    reciprocal_rank_fusion,
    RRFResult,
    DEFAULT_RRF_K,
    MAX_TOP_K,
)


class TestRRFService(unittest.TestCase):

    def setUp(self):

        self.rankings = {
            "vector": ["a", "b", "c"],
            "bm25": ["a", "c", "b"],
        }

    # Configuration tests

    def test_default_rrf_constant(self):

        self.assertEqual(DEFAULT_RRF_K, 60)

    def test_max_top_k(self):

        self.assertEqual(MAX_TOP_K, 100)

    # Ranking correctness

    def test_single_source_ranking(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b", "c"],
        })

        self.assertEqual(
            [r.chunk_id for r in results],
            ["a", "b", "c"],
        )

    def test_identical_rankings(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b"],
            "bm25": ["a", "b"],
        })

        self.assertEqual(
            [r.chunk_id for r in results],
            ["a", "b"],
        )

        self.assertAlmostEqual(
            results[0].score,
            2 / 61,
        )

    def test_overlapping_rankings(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b"],
            "bm25": ["b", "c"],
        })

        self.assertEqual(results[0].chunk_id, "b")

        self.assertEqual(
            {r.chunk_id for r in results},
            {"a", "b", "c"},
        )

    def test_disjoint_rankings(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b"],
            "bm25": ["c", "d"],
        })

        self.assertEqual(
            {r.chunk_id for r in results},
            {"a", "b", "c", "d"},
        )

    def test_exact_rrf_score(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        self.assertAlmostEqual(
            results[0].score,
            2 / 61,
            places=14,
        )

    def test_partial_overlap_score(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b"],
            "bm25": ["b", "c"],
        })

        scores = {
            r.chunk_id: r.score
            for r in results
        }

        self.assertAlmostEqual(
            scores["b"],
            1 / 62 + 1 / 61,
        )

        self.assertAlmostEqual(
            scores["a"],
            1 / 61,
        )

    def test_multiple_retrieval_sources(self):

        results = reciprocal_rank_fusion({
            "vector": ["a", "b"],
            "bm25": ["a", "c"],
            "additional": ["a", "d"],
        })

        self.assertEqual(results[0].chunk_id, "a")

        self.assertAlmostEqual(
            results[0].score,
            3 / 61,
        )

    def test_custom_rrf_constant(self):

        results = reciprocal_rank_fusion(
            self.rankings,
            k=10,
        )

        self.assertAlmostEqual(
            results[0].score,
            2 / 11,
        )

    def test_scores_are_positive_and_finite(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        for result in results:

            self.assertTrue(isfinite(result.score))
            self.assertGreater(result.score, 0)

    def test_scores_descending(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        scores = [r.score for r in results]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True),
        )

    def test_sequential_output_ranks(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        self.assertEqual(
            [r.rank for r in results],
            [1, 2, 3],
        )

    def test_result_type(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        self.assertIsInstance(
            results[0],
            RRFResult,
        )

    # Determinism and provenance

    def test_deterministic_tie_breaking(self):

        results = reciprocal_rank_fusion({
            "vector": ["b", "a"],
            "bm25": ["a", "b"],
        })

        self.assertEqual(
            [r.chunk_id for r in results],
            ["a", "b"],
        )

        self.assertEqual(
            results[0].score,
            results[1].score,
        )

    def test_source_order_independence(self):

        first = reciprocal_rank_fusion({
            "vector": ["a", "b", "c"],
            "bm25": ["a", "c", "b"],
        })

        second = reciprocal_rank_fusion({
            "bm25": ["a", "c", "b"],
            "vector": ["a", "b", "c"],
        })

        self.assertEqual(first, second)

    def test_repeated_execution_deterministic(self):

        first = reciprocal_rank_fusion(
            self.rankings
        )

        second = reciprocal_rank_fusion(
            self.rankings
        )

        self.assertEqual(first, second)

    def test_source_ranks_preserved(self):

        results = reciprocal_rank_fusion(
            self.rankings
        )

        by_id = {
            r.chunk_id: r
            for r in results
        }

        self.assertEqual(
            by_id["b"].source_ranks,
            {"vector": 2, "bm25": 3},
        )

    def test_missing_source_not_fabricated(self):

        results = reciprocal_rank_fusion({
            "vector": ["a"],
            "bm25": ["b"],
        })

        by_id = {
            r.chunk_id: r
            for r in results
        }

        self.assertEqual(
            by_id["a"].source_ranks,
            {"vector": 1},
        )

    def test_input_rankings_not_modified(self):

        original = {
            source: list(ids)
            for source, ids in self.rankings.items()
        }

        reciprocal_rank_fusion(self.rankings)

        self.assertEqual(
            self.rankings,
            original,
        )

    # Empty rankings and limits

    def test_empty_rankings(self):

        self.assertEqual(
            reciprocal_rank_fusion({}),
            [],
        )

    def test_all_sources_empty(self):

        self.assertEqual(
            reciprocal_rank_fusion({
                "vector": [],
                "bm25": [],
            }),
            [],
        )

    def test_one_source_empty(self):

        results = reciprocal_rank_fusion({
            "vector": [],
            "bm25": ["a", "b"],
        })

        self.assertEqual(
            [r.chunk_id for r in results],
            ["a", "b"],
        )

    def test_top_k_limit(self):

        results = reciprocal_rank_fusion(
            self.rankings,
            top_k=1,
        )

        self.assertEqual(len(results), 1)

    def test_top_k_exceeds_available_results(self):

        results = reciprocal_rank_fusion(
            self.rankings,
            top_k=100,
        )

        self.assertEqual(len(results), 3)

    def test_default_top_k(self):

        results = reciprocal_rank_fusion({
            "vector": [
                f"chunk_{i}"
                for i in range(20)
            ],
        })

        self.assertEqual(len(results), 10)

    # Input validation

    def test_invalid_rankings_type(self):

        with self.assertRaises(TypeError):

            reciprocal_rank_fusion(["a", "b"])

    def test_invalid_source_name(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion({
                123: ["a"],
            })

    def test_blank_source_name(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion({
                "   ": ["a"],
            })

    def test_invalid_source_rankings_type(self):

        with self.assertRaises(TypeError):

            reciprocal_rank_fusion({
                "vector": ("a", "b"),
            })

    def test_invalid_chunk_id_type(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion({
                "vector": [123],
            })

    def test_blank_chunk_id(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion({
                "vector": ["   "],
            })

    def test_duplicate_chunk_in_source(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion({
                "vector": ["a", "a"],
            })

    def test_same_chunk_across_sources_allowed(self):

        results = reciprocal_rank_fusion({
            "vector": ["a"],
            "bm25": ["a"],
        })

        self.assertEqual(len(results), 1)

        self.assertEqual(
            len(results[0].source_ranks),
            2,
        )

    def test_invalid_rrf_constants(self):

        for value in [0, -1, True, 1.5, "60", None]:

            with self.subTest(k=value):

                with self.assertRaises(ValueError):

                    reciprocal_rank_fusion(
                        self.rankings,
                        k=value,
                    )

    def test_invalid_top_k_values(self):

        for value in [0, -1, True, 1.5, "10", None]:

            with self.subTest(top_k=value):

                with self.assertRaises(ValueError):

                    reciprocal_rank_fusion(
                        self.rankings,
                        top_k=value,
                    )

    def test_excessive_top_k(self):

        with self.assertRaises(ValueError):

            reciprocal_rank_fusion(
                self.rankings,
                top_k=101,
            )

    # Real document ranking regression

    def test_actual_document_rankings(self):

        results = reciprocal_rank_fusion({
            "vector": [
                "chunk_0",
                "chunk_3",
                "chunk_1",
            ],
            "bm25": [
                "chunk_0",
                "chunk_1",
                "chunk_3",
            ],
        })

        self.assertEqual(
            [r.chunk_id for r in results],
            ["chunk_0", "chunk_1", "chunk_3"],
        )

        self.assertAlmostEqual(
            results[0].score,
            0.03278688524590164,
        )

        self.assertAlmostEqual(
            results[1].score,
            1 / 62 + 1 / 63,
        )

        self.assertEqual(
            results[1].score,
            results[2].score,
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
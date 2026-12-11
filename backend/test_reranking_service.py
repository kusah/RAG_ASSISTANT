import unittest

from dataclasses import replace
from unittest.mock import patch, MagicMock

import numpy as np

from app.services import reranking_service

from app.services.reranking_service import (
    rerank_chunks,
    RerankedResult,
)

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)


class TestRerankingService(unittest.TestCase):

    def setUp(self):

        self.query = "What are the required technical skills?"

        self.model = MagicMock()

        self.model.predict.return_value = np.array(
            [0.2, 0.9, 0.1]
        )

        self.patcher = patch.object(
            reranking_service,
            "get_reranker_model",
            return_value=self.model,
        )

        self.mock_loader = self.patcher.start()

        self.addCleanup(self.patcher.stop)

        self.candidates = [
            self.create_candidate(
                "chunk_0",
                "Job responsibilities and company information",
                1,
            ),
            self.create_candidate(
                "chunk_1",
                "Required skills include Python and ML",
                2,
            ),
            self.create_candidate(
                "chunk_2",
                "Preferred candidate profile",
                3,
            ),
        ]

    def create_candidate(self, chunk_id, text, rank):

        return HybridRetrievalResult(
            chunk_id=chunk_id,
            text=text,
            metadata={
                "user_id": 1,
                "document_id": 1,
                "page_number": 1,
                "chunk_index": rank - 1,
                "has_page_metadata": True,
                "sha256_hash": "a" * 64,
                "ingestion_id": "b" * 32,
            },
            score=0.03,
            rank=rank,
            source_ranks={
                "vector": rank,
                "bm25": rank,
            },
            vector_distance=0.4,
            bm25_score=2.0,
        )

    def run_reranking(self, **overrides):

        arguments = {
            "query": self.query,
            "candidates": self.candidates,
            "top_k": 3,
            "batch_size": 1,
        }

        arguments.update(overrides)

        return rerank_chunks(**arguments)

    # Ranking correctness

    def test_relevant_evidence_ranked_first(self):

        results = self.run_reranking()

        self.assertEqual(
            results[0].chunk_id,
            "chunk_1",
        )

    def test_complete_ranking_order(self):

        results = self.run_reranking()

        self.assertEqual(
            [r.chunk_id for r in results],
            ["chunk_1", "chunk_0", "chunk_2"],
        )

    def test_sequential_ranks(self):

        self.assertEqual(
            [r.rank for r in self.run_reranking()],
            [1, 2, 3],
        )

    def test_descending_scores(self):

        scores = [
            r.reranker_score
            for r in self.run_reranking()
        ]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True),
        )

    def test_result_type(self):

        self.assertIsInstance(
            self.run_reranking()[0],
            RerankedResult,
        )

    def test_top_k_enforcement(self):

        self.assertEqual(
            len(self.run_reranking(top_k=1)),
            1,
        )

    def test_top_k_larger_than_candidates(self):

        self.assertEqual(
            len(self.run_reranking(top_k=10)),
            3,
        )

    def test_negative_scores_supported(self):

        self.model.predict.return_value = np.array(
            [-5.0, -1.0, -10.0]
        )

        self.assertEqual(
            self.run_reranking()[0].chunk_id,
            "chunk_1",
        )

    def test_ties_use_hybrid_rank(self):

        self.model.predict.return_value = np.array(
            [0.5, 0.5, 0.5]
        )

        self.assertEqual(
            [r.chunk_id for r in self.run_reranking()],
            ["chunk_0", "chunk_1", "chunk_2"],
        )

    def test_ties_use_chunk_id(self):

        candidates = [
            replace(self.candidates[1], rank=1),
            self.candidates[0],
        ]

        self.model.predict.return_value = np.array(
            [0.5, 0.5]
        )

        results = self.run_reranking(
            candidates=candidates
        )

        self.assertEqual(
            [r.chunk_id for r in results],
            ["chunk_0", "chunk_1"],
        )

    def test_single_candidate(self):

        self.model.predict.return_value = np.array(
            [0.8]
        )

        results = self.run_reranking(
            candidates=[self.candidates[0]]
        )

        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].rank, 1)

    # Evidence provenance

    def test_hybrid_rank_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].hybrid_rank,
            2,
        )

    def test_hybrid_score_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].hybrid_score,
            self.candidates[1].score,
        )

    def test_metadata_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].metadata,
            self.candidates[1].metadata,
        )

    def test_source_ranks_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].source_ranks,
            self.candidates[1].source_ranks,
        )

    def test_vector_distance_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].vector_distance,
            self.candidates[1].vector_distance,
        )

    def test_bm25_score_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].bm25_score,
            self.candidates[1].bm25_score,
        )

    def test_evidence_text_preserved(self):

        self.assertEqual(
            self.run_reranking()[0].text,
            self.candidates[1].text,
        )

    def test_metadata_copied(self):

        result = self.run_reranking()[0]

        self.assertIsNot(
            result.metadata,
            self.candidates[1].metadata,
        )

    def test_source_ranks_copied(self):

        result = self.run_reranking()[0]

        self.assertIsNot(
            result.source_ranks,
            self.candidates[1].source_ranks,
        )

    def test_input_order_unchanged(self):

        original = list(self.candidates)

        self.run_reranking()

        self.assertEqual(
            self.candidates,
            original,
        )

    # Model execution

    def test_empty_candidates_skip_model(self):

        self.assertEqual(
            self.run_reranking(candidates=[]),
            [],
        )

        self.mock_loader.assert_not_called()

    def test_model_receives_correct_pairs(self):

        self.run_reranking()

        expected_pairs = [
            (self.query, candidate.text)
            for candidate in self.candidates
        ]

        self.model.predict.assert_called_once_with(
            expected_pairs,
            batch_size=1,
            show_progress_bar=False,
        )

    def test_custom_batch_size(self):

        self.run_reranking(batch_size=2)

        self.assertEqual(
            self.model.predict.call_args.kwargs[
                "batch_size"
            ],
            2,
        )

    def test_query_whitespace_removed(self):

        self.run_reranking(
            query=f"  {self.query}  "
        )

        pairs = self.model.predict.call_args.args[0]

        self.assertEqual(
            pairs[0][0],
            self.query,
        )

    # Input validation

    def test_invalid_query_type(self):

        with self.assertRaises(TypeError):
            self.run_reranking(query=123)

    def test_empty_query(self):

        with self.assertRaises(ValueError):
            self.run_reranking(query="   ")

    def test_invalid_top_k(self):

        for value in [0, -1, 101, True, 1.5]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.run_reranking(top_k=value)

    def test_invalid_batch_size(self):

        for value in [0, -1, 33, True, 1.5]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.run_reranking(batch_size=value)

    def test_invalid_candidate_container(self):

        with self.assertRaises(TypeError):
            self.run_reranking(candidates=None)

    def test_excessive_candidates(self):

        with self.assertRaises(ValueError):
            self.run_reranking(
                candidates=self.candidates * 34
            )

    def test_invalid_candidate_type(self):

        with self.assertRaises(TypeError):
            self.run_reranking(candidates=["invalid"])

    def test_invalid_chunk_id(self):

        candidate = replace(
            self.candidates[0],
            chunk_id="",
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_duplicate_chunk_id(self):

        with self.assertRaises(ValueError):
            self.run_reranking(
                candidates=[
                    self.candidates[0],
                    self.candidates[0],
                ]
            )

    def test_empty_evidence(self):

        candidate = replace(
            self.candidates[0],
            text="   ",
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_invalid_metadata(self):

        candidate = replace(
            self.candidates[0],
            metadata=None,
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_missing_page_provenance(self):

        candidate = replace(
            self.candidates[0],
            metadata={},
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_invalid_hybrid_rank(self):

        candidate = replace(
            self.candidates[0],
            rank=0,
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_nonfinite_hybrid_score(self):

        candidate = replace(
            self.candidates[0],
            score=float("nan"),
        )

        with self.assertRaises(ValueError):
            self.run_reranking(candidates=[candidate])

    def test_invalid_input_skips_model(self):

        with self.assertRaises(ValueError):
            self.run_reranking(query="")

        self.mock_loader.assert_not_called()

    # Model failure handling

    def test_invalid_output_shape(self):

        self.model.predict.return_value = np.array(
            [[0.1], [0.2], [0.3]]
        )

        with self.assertRaises(RuntimeError):
            self.run_reranking()

    def test_incorrect_score_count(self):

        self.model.predict.return_value = np.array(
            [0.1, 0.2]
        )

        with self.assertRaises(RuntimeError):
            self.run_reranking()

    def test_nan_scores_rejected(self):

        self.model.predict.return_value = np.array(
            [0.1, float("nan"), 0.3]
        )

        with self.assertRaises(RuntimeError):
            self.run_reranking()

    def test_infinite_scores_rejected(self):

        self.model.predict.return_value = np.array(
            [0.1, float("inf"), 0.3]
        )

        with self.assertRaises(RuntimeError):
            self.run_reranking()

    def test_model_failure_propagates(self):

        self.model.predict.side_effect = RuntimeError(
            "Inference failed"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Inference failed",
        ):
            self.run_reranking()


if __name__ == "__main__":

    unittest.main(verbosity=2)
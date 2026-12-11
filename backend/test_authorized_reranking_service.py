import unittest

from dataclasses import replace
from unittest.mock import MagicMock, patch

from app.services.authorized_reranking_service import (
    search_reranked_chunks,
)

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


SERVICE = "app.services.authorized_reranking_service"


class TestAuthorizedRerankingService(unittest.TestCase):

    def setUp(self):

        self.db = MagicMock()

        self.candidate = HybridRetrievalResult(
            chunk_id="chunk_1",
            text="Required technical skills include Python.",
            metadata={
                "user_id": 1,
                "document_id": 1,
                "page_number": 1,
                "chunk_index": 0,
                "has_page_metadata": True,
                "sha256_hash": "a" * 64,
                "ingestion_id": "b" * 32,
            },
            score=0.03,
            rank=1,
            source_ranks={
                "vector": 1,
                "bm25": 1,
            },
            vector_distance=0.4,
            bm25_score=2.0,
        )

        self.candidates = [self.candidate]

        self.contexts = {
            "chunk_1": "AI Developer Intern",
        }

        self.expected_results = [MagicMock()]

        self.hybrid = self.start_patch(
            "search_hybrid_chunks"
        )

        self.context_builder = self.start_patch(
            "build_document_contexts"
        )

        self.reranker = self.start_patch(
            "rerank_chunks"
        )

        self.hybrid.return_value = self.candidates
        self.context_builder.return_value = self.contexts
        self.reranker.return_value = self.expected_results

    def start_patch(self, name):

        patcher = patch(f"{SERVICE}.{name}")

        mocked = patcher.start()

        self.addCleanup(patcher.stop)

        return mocked

    def search(self, **overrides):

        arguments = {
            "db": self.db,
            "query": "Required technical skills",
            "user_id": 1,
        }

        arguments.update(overrides)

        return search_reranked_chunks(**arguments)

    # Pipeline correctness

    def test_default_pipeline(self):

        results = self.search()

        self.assertEqual(
            results,
            self.expected_results,
        )

    def test_default_hybrid_parameters(self):

        self.search()

        self.hybrid.assert_called_once_with(
            db=self.db,
            query="Required technical skills",
            user_id=1,
            document_id=None,
            top_k=10,
            candidate_k=20,
        )

    def test_custom_candidate_parameters(self):

        self.search(
            top_k=3,
            rerank_k=8,
            candidate_k=15,
        )

        self.hybrid.assert_called_once_with(
            db=self.db,
            query="Required technical skills",
            user_id=1,
            document_id=None,
            top_k=8,
            candidate_k=15,
        )

    def test_baseline_mode(self):

        self.search()

        self.reranker.assert_called_once_with(
            query="Required technical skills",
            candidates=self.candidates,
            top_k=5,
            document_contexts=None,
        )

    def test_context_aware_mode(self):

        self.search(context_aware=True)

        self.reranker.assert_called_once_with(
            query="Required technical skills",
            candidates=self.candidates,
            top_k=5,
            document_contexts=self.contexts,
        )

    def test_authorization_recheck_baseline(self):

        self.search(context_aware=False)

        self.context_builder.assert_called_once_with(
            db=self.db,
            user_id=1,
            candidates=self.candidates,
        )

    def test_authorization_recheck_contextual(self):

        self.search(context_aware=True)

        self.context_builder.assert_called_once_with(
            db=self.db,
            user_id=1,
            candidates=self.candidates,
        )

    def test_query_normalization(self):

        self.search(query="  Python skills  ")

        self.assertEqual(
            self.hybrid.call_args.kwargs["query"],
            "Python skills",
        )

        self.assertEqual(
            self.reranker.call_args.kwargs["query"],
            "Python skills",
        )

    def test_document_scope_forwarded(self):

        self.search(document_id=1)

        self.assertEqual(
            self.hybrid.call_args.kwargs["document_id"],
            1,
        )

    def test_custom_top_k_forwarded(self):

        self.search(top_k=2)

        self.assertEqual(
            self.reranker.call_args.kwargs["top_k"],
            2,
        )

    def test_pipeline_execution_order(self):

        manager = MagicMock()

        manager.attach_mock(self.hybrid, "hybrid")
        manager.attach_mock(
            self.context_builder,
            "authorize",
        )
        manager.attach_mock(
            self.reranker,
            "rerank",
        )

        self.search(context_aware=True)

        self.assertEqual(
            [call[0] for call in manager.mock_calls],
            ["hybrid", "authorize", "rerank"],
        )

    # Authorization and failure handling

    def test_empty_candidates(self):

        self.hybrid.return_value = []

        self.assertEqual(self.search(), [])

        self.context_builder.assert_not_called()
        self.reranker.assert_not_called()

    def test_empty_contextual_candidates(self):

        self.hybrid.return_value = []

        self.assertEqual(
            self.search(context_aware=True),
            [],
        )

        self.context_builder.assert_not_called()
        self.reranker.assert_not_called()

    def test_unauthorized_hybrid_retrieval(self):

        self.hybrid.side_effect = DocumentAccessError(
            "Document unavailable."
        )

        with self.assertRaises(DocumentAccessError):
            self.search(document_id=999)

        self.context_builder.assert_not_called()
        self.reranker.assert_not_called()

    def test_authorization_failure_baseline(self):

        self.context_builder.side_effect = (
            DocumentAccessError("Document unavailable.")
        )

        with self.assertRaises(DocumentAccessError):
            self.search(context_aware=False)

        self.reranker.assert_not_called()

    def test_authorization_failure_contextual(self):

        self.context_builder.side_effect = (
            DocumentAccessError("Document unavailable.")
        )

        with self.assertRaises(DocumentAccessError):
            self.search(context_aware=True)

        self.reranker.assert_not_called()

    def test_unexpected_document_rejected(self):

        metadata = dict(self.candidate.metadata)
        metadata["document_id"] = 2

        self.hybrid.return_value = [
            replace(
                self.candidate,
                metadata=metadata,
            )
        ]

        with self.assertRaises(RuntimeError):
            self.search(document_id=1)

        self.context_builder.assert_not_called()
        self.reranker.assert_not_called()

    def test_hybrid_failure_propagates(self):

        self.hybrid.side_effect = RuntimeError(
            "Retrieval failed."
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Retrieval failed",
        ):
            self.search()

        self.reranker.assert_not_called()

    def test_database_failure_propagates(self):

        self.context_builder.side_effect = RuntimeError(
            "Database unavailable."
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Database unavailable",
        ):
            self.search()

        self.reranker.assert_not_called()

    def test_model_failure_propagates(self):

        self.reranker.side_effect = RuntimeError(
            "Model inference failed."
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Model inference failed",
        ):
            self.search()

    # Input validation

    def test_invalid_query_type(self):

        for value in [None, 123, True, []]:

            with self.subTest(value=value):

                with self.assertRaises(TypeError):
                    self.search(query=value)

        self.hybrid.assert_not_called()

    def test_empty_query(self):

        for value in ["", "   ", "\n\t"]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(query=value)

        self.hybrid.assert_not_called()

    def test_invalid_user_id(self):

        for value in [0, -1, True, "1", None]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(user_id=value)

        self.hybrid.assert_not_called()

    def test_invalid_document_id(self):

        for value in [0, -1, True, "1"]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(document_id=value)

        self.hybrid.assert_not_called()

    def test_invalid_top_k(self):

        for value in [0, -1, True, "5", 101]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(top_k=value)

        self.hybrid.assert_not_called()

    def test_invalid_candidate_k(self):

        for value in [0, -1, True, "20", 101]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(candidate_k=value)

        self.hybrid.assert_not_called()

    def test_invalid_rerank_k(self):

        for value in [0, -1, True, "10", 101]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.search(rerank_k=value)

        self.hybrid.assert_not_called()

    def test_top_k_exceeds_rerank_k(self):

        with self.assertRaises(ValueError):
            self.search(top_k=11, rerank_k=10)

        self.hybrid.assert_not_called()

    def test_rerank_k_exceeds_candidate_k(self):

        with self.assertRaises(ValueError):
            self.search(
                rerank_k=21,
                candidate_k=20,
            )

        self.hybrid.assert_not_called()

    def test_invalid_context_aware_type(self):

        for value in [0, 1, None, "true", []]:

            with self.subTest(value=value):

                with self.assertRaises(TypeError):
                    self.search(context_aware=value)

        self.hybrid.assert_not_called()

    def test_minimum_valid_limits(self):

        results = self.search(
            top_k=1,
            rerank_k=1,
            candidate_k=1,
        )

        self.assertEqual(
            results,
            self.expected_results,
        )

    def test_maximum_valid_limits(self):

        results = self.search(
            top_k=100,
            rerank_k=100,
            candidate_k=100,
        )

        self.assertEqual(
            results,
            self.expected_results,
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
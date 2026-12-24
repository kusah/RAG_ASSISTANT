import unittest

from unittest.mock import patch

import test_authorized_retrieval_service as vector_tests

from app.services.authorized_reranking_service import (
    search_reranked_chunks,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


SERVICE = "app.services.authorized_reranking_service"

INCOMPLETE_STATUSES = (
    "pending",
    "processing",
    "failed",
)


class TestRerankingAuthorizationIntegration(
    unittest.TestCase
):

    @classmethod
    def setUpClass(cls):
        vector_tests.TestAuthorizedRetrievalService.setUpClass.__func__(cls)

    def setUp(self):

        vector_tests.TestAuthorizedRetrievalService.setUp(self)

        bm25_patch = patch(
            "app.services.authorized_bm25_service.collection",
            self.collection,
        )

        bm25_patch.start()

        self.addCleanup(bm25_patch.stop)

        reranker_patch = patch(
            f"{SERVICE}.rerank_chunks",
            side_effect=self.fake_reranker,
        )

        self.reranker = reranker_patch.start()

        self.addCleanup(reranker_patch.stop)

    create_document = vector_tests.TestAuthorizedRetrievalService.create_document

    add_vector = vector_tests.TestAuthorizedRetrievalService.add_vector

    @staticmethod
    def fake_reranker(
        query,
        candidates,
        top_k,
        document_contexts=None,
    ):
        return candidates[:top_k]

    def search(self, **overrides):

        arguments = {
            "db": self.db,
            "query": "Secure document evidence",
            "user_id": 1,
            "top_k": 5,
        }

        arguments.update(overrides)

        return search_reranked_chunks(**arguments)

    def create_indexed_document(self, **kwargs):

        document, ingestion_id = self.create_document(
            **kwargs
        )

        self.add_vector(document, ingestion_id)

        return document

    def assert_explicit_document_blocked(self, status):

        document = self.create_indexed_document(
            status=status
        )

        for context_aware in [False, True]:

            with self.subTest(
                status=status,
                context_aware=context_aware,
            ):

                self.reranker.reset_mock()

                with self.assertRaises(
                    DocumentAccessError
                ):

                    self.search(
                        document_id=document.id,
                        context_aware=context_aware,
                    )

                self.reranker.assert_not_called()

    def assert_global_document_excluded(self, status):

        completed = self.create_indexed_document(
            status="completed"
        )

        incomplete = self.create_indexed_document(
            status=status
        )

        for context_aware in [False, True]:

            with self.subTest(
                status=status,
                context_aware=context_aware,
            ):

                self.reranker.reset_mock()

                results = self.search(
                    context_aware=context_aware
                )

                self.assertEqual(len(results), 1)

                self.assertEqual(
                    results[0].metadata["document_id"],
                    completed.id,
                )

                self.reranker.assert_called_once()

                candidates = (
                    self.reranker.call_args.kwargs[
                        "candidates"
                    ]
                )

                candidate_document_ids = {
                    item.metadata["document_id"]
                    for item in candidates
                }

                self.assertNotIn(
                    incomplete.id,
                    candidate_document_ids,
                )

                self.assertEqual(
                    candidate_document_ids,
                    {completed.id},
                )

    def test_pending_explicit_search_blocked(self):

        self.assert_explicit_document_blocked(
            "pending"
        )

    def test_processing_explicit_search_blocked(self):

        self.assert_explicit_document_blocked(
            "processing"
        )

    def test_failed_explicit_search_blocked(self):

        self.assert_explicit_document_blocked(
            "failed"
        )

    def test_pending_global_search_excluded(self):

        self.assert_global_document_excluded(
            "pending"
        )

    def test_processing_global_search_excluded(self):

        self.assert_global_document_excluded(
            "processing"
        )

    def test_failed_global_search_excluded(self):

        self.assert_global_document_excluded(
            "failed"
        )

    def test_only_incomplete_documents_returns_empty(self):

        for status in INCOMPLETE_STATUSES:

            self.create_indexed_document(
                status=status
            )

        for context_aware in [False, True]:

            with self.subTest(
                context_aware=context_aware
            ):

                self.reranker.reset_mock()

                results = self.search(
                    context_aware=context_aware
                )

                self.assertEqual(results, [])

                self.reranker.assert_not_called()

    def test_mixed_document_statuses(self):

        completed = self.create_indexed_document(
            status="completed"
        )

        for status in INCOMPLETE_STATUSES:

            self.create_indexed_document(
                status=status
            )

        for context_aware in [False, True]:

            with self.subTest(
                context_aware=context_aware
            ):

                self.reranker.reset_mock()

                results = self.search(
                    context_aware=context_aware
                )

                self.assertEqual(len(results), 1)

                self.assertEqual(
                    results[0].metadata["document_id"],
                    completed.id,
                )

                self.reranker.assert_called_once()

                candidates = (
                    self.reranker.call_args.kwargs[
                        "candidates"
                    ]
                )

                self.assertEqual(
                    {
                        item.metadata["document_id"]
                        for item in candidates
                    },
                    {completed.id},
                )

    def test_cross_user_document_explicitly_blocked(self):

        document = self.create_indexed_document(
            user_id=2,
            status="completed",
        )

        for context_aware in [False, True]:

            with self.subTest(
                context_aware=context_aware
            ):

                self.reranker.reset_mock()

                with self.assertRaises(
                    DocumentAccessError
                ):

                    self.search(
                        document_id=document.id,
                        context_aware=context_aware,
                    )

                self.reranker.assert_not_called()

    def test_cross_user_global_search_excluded(self):

        self.create_indexed_document(
            user_id=2,
            status="completed",
        )

        for context_aware in [False, True]:

            with self.subTest(
                context_aware=context_aware
            ):

                self.reranker.reset_mock()

                results = self.search(
                    context_aware=context_aware
                )

                self.assertEqual(results, [])

                self.reranker.assert_not_called()

    def test_completed_document_remains_accessible(self):

        document = self.create_indexed_document(
            status="completed"
        )

        for context_aware in [False, True]:

            with self.subTest(
                context_aware=context_aware
            ):

                self.reranker.reset_mock()

                results = self.search(
                    document_id=document.id,
                    context_aware=context_aware,
                )

                self.assertEqual(len(results), 1)

                self.assertEqual(
                    results[0].metadata["document_id"],
                    document.id,
                )

                self.reranker.assert_called_once()


if __name__ == "__main__":
    unittest.main(verbosity=2)
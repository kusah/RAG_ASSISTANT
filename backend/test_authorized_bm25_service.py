import unittest

from unittest.mock import patch
from uuid import uuid4

from app.services import authorized_bm25_service

from app.services.authorized_bm25_service import (
    search_authorized_bm25,
    AuthorizedBM25Result,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)

from app.services.page_chunking_service import (
    DocumentChunk,
)

import test_authorized_retrieval_service as vector_tests


class TestAuthorizedBM25Service(unittest.TestCase):

    # Reuse existing isolated test infrastructure.

    @classmethod
    def setUpClass(cls):

        vector_tests.TestAuthorizedRetrievalService \
            .setUpClass.__func__(cls)

    def setUp(self):

        vector_tests.TestAuthorizedRetrievalService \
            .setUp(self)

        patcher = patch.object(
            authorized_bm25_service,
            "collection",
            self.collection,
        )

        patcher.start()

        self.addCleanup(patcher.stop)

    create_document = (
        vector_tests.TestAuthorizedRetrievalService
        .create_document
    )

    add_vector = (
        vector_tests.TestAuthorizedRetrievalService
        .add_vector
    )

    def search(self, **overrides):

        data = {
            "db": self.db,
            "query": "document evidence",
            "user_id": 1,
            "top_k": 10,
        }

        data.update(overrides)

        return search_authorized_bm25(**data)

    # Authorized retrieval tests

    def test_own_completed_document(self):

        document, ingestion_id = self.create_document()

        ids = self.add_vector(document, ingestion_id)

        results = self.search()

        self.assertEqual(
            [result.chunk_id for result in results],
            ids,
        )

    def test_specific_document_access(self):

        document, ingestion_id = self.create_document()

        ids = self.add_vector(document, ingestion_id)

        results = self.search(document_id=document.id)

        self.assertEqual(results[0].chunk_id, ids[0])

    def test_result_type(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        results = self.search()

        self.assertIsInstance(
            results[0],
            AuthorizedBM25Result,
        )

    def test_page_metadata_preserved(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        metadata = self.search()[0].metadata

        self.assertEqual(metadata["page_number"], 1)
        self.assertEqual(metadata["page_chunk_index"], 0)
        self.assertTrue(metadata["has_page_metadata"])

    def test_hash_metadata_preserved(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.assertEqual(
            self.search()[0].metadata["sha256_hash"],
            document.sha256_hash,
        )

    def test_multiple_authorized_documents(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        first_vectors = self.add_vector(first, first_id)
        second_vectors = self.add_vector(second, second_id)

        results = self.search()

        self.assertEqual(
            {result.chunk_id for result in results},
            set(first_vectors + second_vectors),
        )

    def test_specific_document_filter(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        ids = self.add_vector(first, first_id)

        self.add_vector(second, second_id)

        results = self.search(document_id=first.id)

        self.assertEqual(
            [result.chunk_id for result in results],
            ids,
        )

    def test_top_k_limit(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        self.add_vector(first, first_id)
        self.add_vector(second, second_id)

        self.assertEqual(
            len(self.search(top_k=1)),
            1,
        )

    def test_lexical_ranking(self):

        documents = [
            "Internship roles and responsibilities",
            "Required technical skills Python machine learning",
            "Preferred candidate profile",
        ]

        expected_id = None

        for index, text in enumerate(documents):

            document, ingestion_id = self.create_document()

            ids = self.add_vector(
                document,
                ingestion_id,
                chunks=[text],
                page_metadata=[
                    DocumentChunk(text, 1, 0, 0)
                ],
            )

            if index == 1:
                expected_id = ids[0]

        results = self.search(
            query="required technical skills"
        )

        self.assertEqual(
            results[0].chunk_id,
            expected_id,
        )

    # User isolation tests

    def test_other_user_document_excluded(self):

        document, ingestion_id = self.create_document(
            user_id=2
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    def test_other_user_specific_document_denied(self):

        document, ingestion_id = self.create_document(
            user_id=2
        )

        self.add_vector(document, ingestion_id)

        with self.assertRaises(DocumentAccessError):

            self.search(document_id=document.id)

    def test_mixed_user_documents(self):

        own, own_id = self.create_document(user_id=1)

        other, other_id = self.create_document(user_id=2)

        own_vectors = self.add_vector(own, own_id)

        self.add_vector(other, other_id)

        results = self.search()

        self.assertEqual(
            [result.chunk_id for result in results],
            own_vectors,
        )

    def test_other_user_can_access_own_document(self):

        document, ingestion_id = self.create_document(
            user_id=2
        )

        ids = self.add_vector(document, ingestion_id)

        results = self.search(user_id=2)

        self.assertEqual(results[0].chunk_id, ids[0])

    # Processing status tests

    def test_pending_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="pending"
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    def test_processing_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="processing"
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    def test_failed_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="failed"
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    def test_incomplete_specific_document_denied(self):

        document, ingestion_id = self.create_document(
            status="processing"
        )

        self.add_vector(document, ingestion_id)

        with self.assertRaises(DocumentAccessError):

            self.search(document_id=document.id)

    def test_zero_chunk_document_excluded(self):

        document, ingestion_id = self.create_document(
            chunk_count=0
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    def test_zero_page_document_excluded(self):

        document, ingestion_id = self.create_document(
            page_count=0
        )

        self.add_vector(document, ingestion_id)

        self.assertEqual(self.search(), [])

    # Orphan and stale vector protection

    def test_orphan_vectors_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.db.delete(document)

        self.db.commit()

        self.assertEqual(self.collection.count(), 1)

        self.assertEqual(self.search(), [])

    def test_stale_ingestion_id_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, uuid4().hex)

        self.assertEqual(self.search(), [])

    def test_incorrect_hash_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            sha256_hash="0" * 64,
        )

        self.assertEqual(self.search(), [])

    def test_incorrect_vector_owner_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            user_id=2,
        )

        self.assertEqual(self.search(), [])

    def test_incorrect_vector_document_id_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            document_id=999,
        )

        self.assertEqual(self.search(), [])

    def test_missing_page_metadata_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            page_metadata=None,
        )

        self.assertEqual(self.search(), [])

    def test_invalid_sql_ingestion_identity(self):

        self.create_document(ingestion_id="invalid")

        self.assertEqual(self.search(), [])

    # Empty results and fail-closed behavior

    def test_no_documents(self):

        self.assertEqual(self.search(), [])

    def test_no_matching_keywords(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.assertEqual(
            self.search(query="unknownkeywordxyz"),
            [],
        )

    def test_authorized_document_without_vectors(self):

        self.create_document()

        self.assertEqual(self.search(), [])

    def test_no_unfiltered_collection_access(self):

        with patch.object(
            authorized_bm25_service,
            "collection",
        ) as mocked_collection:

            self.assertEqual(self.search(), [])

            mocked_collection.get.assert_not_called()

    def test_missing_document_denied(self):

        with self.assertRaises(DocumentAccessError):

            self.search(document_id=999)

    # Input validation tests

    def test_empty_query_rejected(self):

        with self.assertRaises(ValueError):

            self.search(query="   ")

    def test_invalid_query_type(self):

        with self.assertRaises(TypeError):

            self.search(query=123)

    def test_invalid_user_id(self):

        with self.assertRaises(ValueError):

            self.search(user_id=0)

    def test_invalid_document_id(self):

        with self.assertRaises(ValueError):

            self.search(document_id=-1)

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            self.search(top_k=0)

    def test_boolean_top_k_rejected(self):

        with self.assertRaises(ValueError):

            self.search(top_k=True)

    def test_excessive_top_k(self):

        with self.assertRaises(ValueError):

            self.search(top_k=101)

    # Defensive metadata validation

    def test_inconsistent_retrieved_data_rejected(self):

        self.create_document()

        with patch.object(
            authorized_bm25_service,
            "collection",
        ) as mocked_collection:

            mocked_collection.get.return_value = {
                "ids": ["chunk_1"],
                "documents": [],
                "metadatas": [],
            }

            with self.assertRaises(RuntimeError):

                self.search()

    def test_unexpected_owner_metadata_rejected(self):

        document, ingestion_id = self.create_document()

        with patch.object(
            authorized_bm25_service,
            "collection",
        ) as mocked_collection:

            mocked_collection.get.return_value = {
                "ids": ["chunk_1"],
                "documents": ["document evidence"],
                "metadatas": [{
                    "user_id": 2,
                    "document_id": document.id,
                    "has_page_metadata": True,
                }],
            }

            with self.assertRaises(RuntimeError):

                self.search()


if __name__ == "__main__":

    unittest.main(verbosity=2)
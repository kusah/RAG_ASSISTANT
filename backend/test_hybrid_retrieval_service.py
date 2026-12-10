import unittest
from math import isfinite
from uuid import uuid4
from unittest.mock import patch

from app.services import authorized_bm25_service
from app.services import hybrid_retrieval_service

from app.services.hybrid_retrieval_service import (
    search_hybrid_chunks,
    HybridRetrievalResult,
)

from app.services.authorized_bm25_service import (
    AuthorizedBM25Result,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)

import test_authorized_retrieval_service as vector_tests


class TestHybridRetrievalService(unittest.TestCase):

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
            "top_k": 5,
            "candidate_k": 10,
        }

        data.update(overrides)

        return search_hybrid_chunks(**data)

    # Integration correctness

    def test_own_completed_document(self):

        document, ingestion_id = self.create_document()

        ids = self.add_vector(document, ingestion_id)

        results = self.search()

        self.assertEqual(
            [r.chunk_id for r in results],
            ids,
        )

    def test_result_type(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.assertIsInstance(
            self.search()[0],
            HybridRetrievalResult,
        )

    def test_both_source_ranks_preserved(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        result = self.search()[0]

        self.assertEqual(
            result.source_ranks,
            {"vector": 1, "bm25": 1},
        )

    def test_exact_fusion_score(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.assertAlmostEqual(
            self.search()[0].score,
            2 / 61,
        )

    def test_custom_rrf_constant(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.assertAlmostEqual(
            self.search(rrf_k=10)[0].score,
            2 / 11,
        )

    def test_original_scores_preserved(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        result = self.search()[0]

        self.assertIsNotNone(result.vector_distance)
        self.assertIsNotNone(result.bm25_score)

        self.assertTrue(isfinite(result.vector_distance))
        self.assertTrue(isfinite(result.bm25_score))

    def test_page_provenance_preserved(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        metadata = self.search()[0].metadata

        self.assertEqual(metadata["page_number"], 1)
        self.assertEqual(metadata["document_id"], document.id)
        self.assertEqual(metadata["user_id"], 1)
        self.assertEqual(
            metadata["sha256_hash"],
            document.sha256_hash,
        )

    def test_duplicate_evidence_fused(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        results = self.search()

        self.assertEqual(len(results), 1)
        self.assertEqual(len(results[0].source_ranks), 2)

    def test_multiple_documents(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        ids = (
            self.add_vector(first, first_id)
            + self.add_vector(second, second_id)
        )

        results = self.search()

        self.assertEqual(
            {r.chunk_id for r in results},
            set(ids),
        )

        self.assertEqual(
            [r.rank for r in results],
            [1, 2],
        )

        scores = [r.score for r in results]

        self.assertEqual(
            scores,
            sorted(scores, reverse=True),
        )

    def test_specific_document_filter(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        ids = self.add_vector(first, first_id)

        self.add_vector(second, second_id)

        results = self.search(document_id=first.id)

        self.assertEqual(
            [r.chunk_id for r in results],
            ids,
        )

    def test_top_k_enforcement(self):

        for _ in range(3):

            document, ingestion_id = self.create_document()

            self.add_vector(document, ingestion_id)

        self.assertEqual(
            len(self.search(top_k=1)),
            1,
        )

    def test_vector_only_result(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        result = self.search(
            query="unknownkeywordxyz"
        )[0]

        self.assertEqual(
            result.source_ranks,
            {"vector": 1},
        )

        self.assertIsNone(result.bm25_score)

        self.assertAlmostEqual(
            result.score,
            1 / 61,
        )

    def test_bm25_only_result(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        with patch.object(
            hybrid_retrieval_service,
            "search_authorized_chunks",
            return_value={
                "ids": [[]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            },
        ):

            result = self.search()[0]

        self.assertEqual(
            result.source_ranks,
            {"bm25": 1},
        )

        self.assertIsNone(result.vector_distance)

    # Cross-user isolation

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

        ids = self.add_vector(own, own_id)

        self.add_vector(other, other_id)

        self.assertEqual(
            [r.chunk_id for r in self.search()],
            ids,
        )

    def test_second_user_own_document(self):

        document, ingestion_id = self.create_document(
            user_id=2
        )

        ids = self.add_vector(document, ingestion_id)

        self.assertEqual(
            [r.chunk_id for r in self.search(user_id=2)],
            ids,
        )

    # Processing status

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

        document, _ = self.create_document(
            status="processing"
        )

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

    # Stale and orphan vector protection

    def test_orphan_vectors_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.db.delete(document)
        self.db.commit()

        self.assertEqual(self.collection.count(), 1)

        self.assertEqual(self.search(), [])

    def test_stale_ingestion_excluded(self):

        document, _ = self.create_document()

        self.add_vector(document, uuid4().hex)

        self.assertEqual(self.search(), [])

    def test_wrong_hash_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            sha256_hash="0" * 64,
        )

        self.assertEqual(self.search(), [])

    def test_wrong_vector_owner_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            user_id=2,
        )

        self.assertEqual(self.search(), [])

    def test_wrong_document_id_excluded(self):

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

    def test_invalid_ingestion_identity(self):

        self.create_document(ingestion_id="invalid")

        self.assertEqual(self.search(), [])

    # Empty results

    def test_no_documents(self):

        self.assertEqual(self.search(), [])

    def test_missing_document_denied(self):

        with self.assertRaises(DocumentAccessError):

            self.search(document_id=999)

    def test_document_without_vectors(self):

        self.create_document()

        self.assertEqual(self.search(), [])

    # Input validation

    def test_invalid_user_id(self):

        with self.assertRaises(ValueError):

            self.search(user_id=0)

    def test_invalid_document_id(self):

        with self.assertRaises(ValueError):

            self.search(document_id=-1)

    def test_empty_query(self):

        with self.assertRaises(ValueError):

            self.search(query="   ")

    def test_invalid_query_type(self):

        with self.assertRaises(TypeError):

            self.search(query=123)

    def test_invalid_top_k(self):

        with self.assertRaises(ValueError):

            self.search(top_k=0)

    def test_excessive_top_k(self):

        with self.assertRaises(ValueError):

            self.search(top_k=101)

    def test_invalid_candidate_k(self):

        with self.assertRaises(ValueError):

            self.search(candidate_k=0)

    def test_excessive_candidate_k(self):

        with self.assertRaises(ValueError):

            self.search(candidate_k=101)

    def test_candidate_k_smaller_than_top_k(self):

        with self.assertRaises(ValueError):

            self.search(top_k=5, candidate_k=3)

    def test_invalid_rrf_constant(self):

        with self.assertRaises(ValueError):

            self.search(rrf_k=0)

    def test_boolean_parameters_rejected(self):

        for parameter in [
            "user_id",
            "document_id",
            "top_k",
            "candidate_k",
            "rrf_k",
        ]:

            with self.subTest(parameter=parameter):

                with self.assertRaises(ValueError):

                    self.search(**{parameter: True})

    # Defensive integration checks

    def test_inconsistent_vector_data_rejected(self):

        with patch.object(
            hybrid_retrieval_service,
            "search_authorized_chunks",
            return_value={
                "ids": [["chunk_1"]],
                "documents": [[]],
                "metadatas": [[]],
                "distances": [[]],
            },
        ):

            with self.assertRaises(RuntimeError):

                self.search()

    def test_conflicting_evidence_rejected(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        original = self.search()[0]

        conflicting = AuthorizedBM25Result(
            chunk_id=original.chunk_id,
            text="Conflicting evidence text",
            metadata=original.metadata,
            score=1.0,
            rank=1,
        )

        with patch.object(
            hybrid_retrieval_service,
            "search_authorized_bm25",
            return_value=[conflicting],
        ):

            with self.assertRaises(RuntimeError):

                self.search()

    def test_unexpected_owner_rejected(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        original = self.search()[0]

        metadata = dict(original.metadata)
        metadata["user_id"] = 2

        invalid = AuthorizedBM25Result(
            chunk_id=original.chunk_id,
            text=original.text,
            metadata=metadata,
            score=1.0,
            rank=1,
        )

        with patch.object(
            hybrid_retrieval_service,
            "search_authorized_bm25",
            return_value=[invalid],
        ):

            with self.assertRaises(RuntimeError):

                self.search()

    def test_nonfinite_bm25_score_rejected(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        original = self.search()[0]

        invalid = AuthorizedBM25Result(
            chunk_id=original.chunk_id,
            text=original.text,
            metadata=original.metadata,
            score=float("nan"),
            rank=1,
        )

        with patch.object(
            hybrid_retrieval_service,
            "search_authorized_bm25",
            return_value=[invalid],
        ):

            with self.assertRaises(RuntimeError):

                self.search()


if __name__ == "__main__":

    unittest.main(verbosity=2)
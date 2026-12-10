import unittest
from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np

from app.services import vector_store
from app.services import retrieval_service


class TestVectorSecurity(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient()

    def setUp(self):
        self.collection_name = f"test_{uuid4().hex}"

        self.collection = self.client.create_collection(
            name=self.collection_name,
            configuration={
                "hnsw": {
                    "space": "cosine"
                }
            },
        )

        self.addCleanup(
            self.client.delete_collection,
            self.collection_name,
        )

        storage_patch = patch.object(
            vector_store,
            "collection",
            self.collection,
        )

        retrieval_patch = patch.object(
            retrieval_service,
            "collection",
            self.collection,
        )

        storage_patch.start()
        retrieval_patch.start()

        self.addCleanup(storage_patch.stop)
        self.addCleanup(retrieval_patch.stop)

        self.ingestion_id = uuid4().hex

        self.chunks = [
            "Document integrity verification",
            "Secure document intelligence",
        ]

        self.embeddings = np.zeros(
            (2, 384),
            dtype=np.float32,
        )

        self.embeddings[0, 0] = 1.0
        self.embeddings[1, 1] = 1.0

    def add_test_chunks(self, **overrides):
        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "document_id": 1,
            "user_id": 1,
            "sha256_hash": "a" * 64,
            "ingestion_id": self.ingestion_id,
        }

        data.update(overrides)

        return vector_store.add_chunks(**data)

    def search(self, **overrides):
        data = {
            "query": "Document integrity",
            "user_id": 1,
            "top_k": 3,
        }

        data.update(overrides)

        with patch.object(
            retrieval_service,
            "generate_embeddings",
            return_value=self.embeddings[:1],
        ):
            return retrieval_service.search_similar_chunks(
                **data
            )

    def test_vector_insertion(self):
        ids = self.add_test_chunks()

        self.assertEqual(len(ids), 2)
        self.assertEqual(self.collection.count(), 2)

    def test_vector_id_format(self):
        ids = self.add_test_chunks()

        self.assertEqual(
            ids,
            [
                f"{self.ingestion_id}_0",
                f"{self.ingestion_id}_1",
            ],
        )

    def test_metadata_correctness(self):
        ids = self.add_test_chunks()

        result = self.collection.get(
            ids=[ids[0]],
            include=["metadatas"],
        )

        metadata = result["metadatas"][0]

        self.assertEqual(metadata["user_id"], 1)
        self.assertEqual(metadata["document_id"], 1)
        self.assertEqual(metadata["chunk_index"], 0)
        self.assertEqual(metadata["sha256_hash"], "a" * 64)

        self.assertEqual(
            metadata["ingestion_id"],
            self.ingestion_id,
        )

    def test_unique_ingestion_identifiers(self):
        first = self.add_test_chunks()

        second = self.add_test_chunks(
            ingestion_id=uuid4().hex,
        )

        self.assertTrue(
            set(first).isdisjoint(second)
        )

        self.assertEqual(self.collection.count(), 4)

    def test_invalid_user_id_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(user_id=0)

    def test_invalid_document_id_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(document_id=-1)

    def test_invalid_ingestion_id_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                ingestion_id="invalid-uuid"
            )

    def test_invalid_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                sha256_hash="invalid-hash"
            )

    def test_empty_chunks_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(chunks=[])

    def test_blank_chunk_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                chunks=["", "Valid text"]
            )

    def test_embedding_count_mismatch(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                embeddings=self.embeddings[:1]
            )

    def test_invalid_embedding_dimension(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                embeddings=np.ones((2, 100))
            )

    def test_nan_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                embeddings=np.full((2, 384), np.nan)
            )

    def test_infinite_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                embeddings=np.full((2, 384), np.inf)
            )

    def test_unnormalized_embedding_rejected(self):
        with self.assertRaises(ValueError):
            self.add_test_chunks(
                embeddings=self.embeddings * 2
            )

    def test_empty_collection_search(self):
        result = self.search()

        self.assertEqual(result["ids"], [[]])

    def test_owner_can_retrieve_chunks(self):
        ids = self.add_test_chunks()

        result = self.search(user_id=1)

        self.assertEqual(
            set(result["ids"][0]),
            set(ids),
        )

    def test_other_user_cannot_retrieve_chunks(self):
        self.add_test_chunks(user_id=1)

        result = self.search(user_id=2)

        self.assertEqual(result["ids"], [[]])

    def test_cross_user_vector_isolation(self):
        first = self.add_test_chunks(user_id=1)

        second = self.add_test_chunks(
            user_id=2,
            ingestion_id=uuid4().hex,
        )

        result1 = self.search(user_id=1)
        result2 = self.search(user_id=2)

        self.assertEqual(
            set(result1["ids"][0]),
            set(first),
        )

        self.assertEqual(
            set(result2["ids"][0]),
            set(second),
        )

    def test_document_specific_retrieval(self):
        first = self.add_test_chunks(document_id=1)

        self.add_test_chunks(
            document_id=2,
            ingestion_id=uuid4().hex,
        )

        result = self.search(document_id=1)

        self.assertEqual(
            set(result["ids"][0]),
            set(first),
        )

    def test_document_filter_preserves_user_isolation(self):
        self.add_test_chunks(
            user_id=1,
            document_id=1,
        )

        result = self.search(
            user_id=2,
            document_id=1,
        )

        self.assertEqual(result["ids"], [[]])

    def test_similarity_ranking(self):
        ids = self.add_test_chunks()

        result = self.search(top_k=2)

        self.assertEqual(
            result["ids"][0][0],
            ids[0],
        )

        self.assertAlmostEqual(
            result["distances"][0][0],
            0.0,
            places=5,
        )

    def test_ingestion_cleanup(self):
        self.add_test_chunks()

        vector_store.delete_ingestion_chunks(
            user_id=1,
            ingestion_id=self.ingestion_id,
        )

        self.assertEqual(self.collection.count(), 0)

    def test_ingestion_cleanup_user_isolation(self):
        self.add_test_chunks()

        vector_store.delete_ingestion_chunks(
            user_id=2,
            ingestion_id=self.ingestion_id,
        )

        self.assertEqual(self.collection.count(), 2)

    def test_document_cleanup(self):
        self.add_test_chunks(document_id=1)

        vector_store.delete_document_chunks(
            user_id=1,
            document_id=1,
        )

        self.assertEqual(self.collection.count(), 0)

    def test_document_cleanup_user_isolation(self):
        self.add_test_chunks(user_id=1)

        second = self.add_test_chunks(
            user_id=2,
            ingestion_id=uuid4().hex,
        )

        vector_store.delete_document_chunks(
            user_id=1,
            document_id=1,
        )

        result = self.collection.get()

        self.assertEqual(
            set(result["ids"]),
            set(second),
        )

    def test_empty_query_rejected(self):
        with self.assertRaises(ValueError):
            self.search(query="   ")

    def test_invalid_top_k_rejected(self):
        with self.assertRaises(ValueError):
            self.search(top_k=0)

    def test_excessive_top_k_rejected(self):
        with self.assertRaises(ValueError):
            self.search(top_k=101)

    def test_invalid_retrieval_user_rejected(self):
        with self.assertRaises(ValueError):
            self.search(user_id=0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
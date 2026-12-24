import unittest
from uuid import uuid4
from unittest.mock import patch
import chromadb
import numpy as np
from app.services import vector_store
from app.services import retrieval_service
from app.services.page_chunking_service import DocumentChunk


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


class TestVectorPageMetadata(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient()

    def setUp(self):
        self.collection_name = f"test_{uuid4().hex}"

        self.collection = self.client.create_collection(
            name=self.collection_name,
            configuration={
                "hnsw": {"space": "cosine"}
            },
        )

        self.addCleanup(
            self.client.delete_collection,
            self.collection_name,
        )

        for module in (vector_store, retrieval_service):
            patcher = patch.object(
                module,
                "collection",
                self.collection,
            )
            patcher.start()
            self.addCleanup(patcher.stop)

        self.ingestion_id = uuid4().hex

        self.chunks = [
            "Introduction to document integrity",
            "SHA-256 verification",
            "Evidence verification",
        ]

        self.metadata = [
            DocumentChunk(self.chunks[0], 1, 0, 0),
            DocumentChunk(self.chunks[1], 1, 1, 1),
            DocumentChunk(self.chunks[2], 3, 2, 0),
        ]

        self.embeddings = np.zeros(
            (3, 384),
            dtype=np.float32,
        )

        for i in range(3):
            self.embeddings[i, i] = 1.0

    def add_chunks(self, **overrides):
        data = {
            "chunks": self.chunks,
            "embeddings": self.embeddings,
            "document_id": 1,
            "user_id": 1,
            "sha256_hash": "a" * 64,
            "ingestion_id": self.ingestion_id,
            "page_metadata": self.metadata,
        }

        data.update(overrides)

        return vector_store.add_chunks(**data)

    def get_metadata(self):
        result = self.collection.get(
            include=["metadatas"]
        )

        return sorted(
            result["metadatas"],
            key=lambda item: item["chunk_index"],
        )

    def assert_metadata_rejected(
        self,
        metadata,
        exception=ValueError,
    ):
        with self.assertRaises(exception):
            self.add_chunks(page_metadata=metadata)

        self.assertEqual(self.collection.count(), 0)

    def test_page_aware_insertion(self):
        ids = self.add_chunks()

        self.assertEqual(len(ids), 3)
        self.assertEqual(self.collection.count(), 3)

    def test_page_numbers_preserved(self):
        self.add_chunks()

        self.assertEqual(
            [m["page_number"] for m in self.get_metadata()],
            [1, 1, 3],
        )

    def test_global_chunk_indexes(self):
        self.add_chunks()

        self.assertEqual(
            [m["chunk_index"] for m in self.get_metadata()],
            [0, 1, 2],
        )

    def test_page_chunk_indexes(self):
        self.add_chunks()

        self.assertEqual(
            [
                m["page_chunk_index"]
                for m in self.get_metadata()
            ],
            [0, 1, 0],
        )

    def test_page_metadata_flag(self):
        self.add_chunks()

        self.assertTrue(
            all(
                m["has_page_metadata"]
                for m in self.get_metadata()
            )
        )

    def test_ownership_metadata_preserved(self):
        self.add_chunks()

        for metadata in self.get_metadata():
            self.assertEqual(metadata["user_id"], 1)
            self.assertEqual(metadata["document_id"], 1)

    def test_integrity_metadata_preserved(self):
        self.add_chunks()

        for metadata in self.get_metadata():
            self.assertEqual(
                metadata["sha256_hash"], "a" * 64
            )
            self.assertEqual(
                metadata["ingestion_id"],
                self.ingestion_id,
            )

    def test_backward_compatibility(self):
        self.add_chunks(page_metadata=None)

        for metadata in self.get_metadata():
            self.assertFalse(
                metadata["has_page_metadata"]
            )
            self.assertNotIn("page_number", metadata)
            self.assertNotIn("page_chunk_index", metadata)

    def test_invalid_metadata_type(self):
        self.assert_metadata_rejected(
            "invalid metadata",
            TypeError,
        )

    def test_metadata_count_mismatch(self):
        self.assert_metadata_rejected(
            self.metadata[:2]
        )

    def test_empty_metadata_rejected(self):
        self.assert_metadata_rejected([])

    def test_invalid_metadata_instance(self):
        self.assert_metadata_rejected(
            ["invalid", "invalid", "invalid"],
            TypeError,
        )

    def test_zero_page_number(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            self.chunks[0], 0, 0, 0
        )

        self.assert_metadata_rejected(metadata)

    def test_negative_page_number(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            self.chunks[0], -1, 0, 0
        )

        self.assert_metadata_rejected(metadata)

    def test_boolean_page_number(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            self.chunks[0], True, 0, 0
        )

        self.assert_metadata_rejected(metadata)

    def test_global_chunk_index_mismatch(self):
        metadata = self.metadata.copy()

        metadata[1] = DocumentChunk(
            self.chunks[1], 1, 5, 1
        )

        self.assert_metadata_rejected(metadata)

    def test_negative_chunk_index(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            self.chunks[0], 1, -1, 0
        )

        self.assert_metadata_rejected(metadata)

    def test_negative_page_chunk_index(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            self.chunks[0], 1, 0, -1
        )

        self.assert_metadata_rejected(metadata)

    def test_chunk_text_mismatch(self):
        metadata = self.metadata.copy()

        metadata[0] = DocumentChunk(
            "Incorrect text", 1, 0, 0
        )

        self.assert_metadata_rejected(metadata)

    def test_unordered_pages(self):
        metadata = [
            DocumentChunk(self.chunks[0], 2, 0, 0),
            DocumentChunk(self.chunks[1], 1, 1, 0),
            DocumentChunk(self.chunks[2], 3, 2, 0),
        ]

        self.assert_metadata_rejected(metadata)

    def test_invalid_page_chunk_sequence(self):
        metadata = self.metadata.copy()

        metadata[1] = DocumentChunk(
            self.chunks[1], 1, 1, 4
        )

        self.assert_metadata_rejected(metadata)

    def test_page_chunk_index_must_reset(self):
        metadata = self.metadata.copy()

        metadata[2] = DocumentChunk(
            self.chunks[2], 3, 2, 2
        )

        self.assert_metadata_rejected(metadata)

    def test_retrieval_returns_page_metadata(self):
        ids = self.add_chunks()

        with patch.object(
            retrieval_service,
            "generate_embeddings",
            return_value=self.embeddings[2:3],
        ):
            result = retrieval_service.search_similar_chunks(
                query="Evidence verification",
                user_id=1,
                top_k=1,
            )

        self.assertEqual(
            result["ids"][0][0], ids[2]
        )

        metadata = result["metadatas"][0][0]

        self.assertEqual(metadata["page_number"], 3)
        self.assertEqual(metadata["page_chunk_index"], 0)
        self.assertEqual(metadata["chunk_index"], 2)

    def test_page_metadata_user_isolation(self):
        self.add_chunks()

        with patch.object(
            retrieval_service,
            "generate_embeddings",
            return_value=self.embeddings[:1],
        ):
            result = retrieval_service.search_similar_chunks(
                query="Document integrity",
                user_id=2,
                top_k=3,
            )

        self.assertEqual(result["ids"], [[]])
        self.assertEqual(result["metadatas"], [[]])

    def test_page_aware_vector_cleanup(self):
        self.add_chunks()

        vector_store.delete_ingestion_chunks(
            user_id=1,
            ingestion_id=self.ingestion_id,
        )

        self.assertEqual(self.collection.count(), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)

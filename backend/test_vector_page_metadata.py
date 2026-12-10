import unittest
from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np

from app.services import vector_store
from app.services import retrieval_service
from app.services.page_chunking_service import DocumentChunk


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
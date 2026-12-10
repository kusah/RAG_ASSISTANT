import unittest
import tempfile

from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np
import pymupdf

from app.services import rag_service
from app.services import vector_store

from app.services.integrity_service import (
    calculate_sha256,
)

from app.services.rag_service import (
    process_document,
    ProcessingResult,
    DocumentProcessingError,
    DocumentIntegrityError,
)


class TestRAGProcessingService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient()

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        self.addCleanup(self.temp_dir.cleanup)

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

        patcher = patch.object(
            vector_store,
            "collection",
            self.collection,
        )

        patcher.start()
        self.addCleanup(patcher.stop)

        self.ingestion_id = uuid4().hex

        self.file_path = self.create_pdf([
            "Document integrity verification",
            "Secure evidence retrieval",
            "Page-aware document intelligence",
        ])

        self.sha256_hash = calculate_sha256(
            self.file_path
        )

    def create_pdf(self, pages, filename="test.pdf"):
        path = self.directory / filename

        with pymupdf.open() as document:

            for text in pages:
                page = document.new_page()

                if text:
                    page.insert_text((72, 72), text)

            document.save(str(path))

        return path

    @staticmethod
    def mock_embeddings(chunks):
        embeddings = np.zeros(
            (len(chunks), 384),
            dtype=np.float32,
        )

        for i in range(len(chunks)):
            embeddings[i, i % 384] = 1.0

        return embeddings

    def process(self, **overrides):
        data = {
            "file_path": self.file_path,
            "document_id": 1,
            "user_id": 1,
            "sha256_hash": self.sha256_hash,
            "ingestion_id": self.ingestion_id,
        }

        data.update(overrides)

        with patch.object(
            rag_service,
            "generate_embeddings",
            side_effect=self.mock_embeddings,
        ):
            return process_document(**data)

    def test_successful_processing(self):
        result = self.process()

        self.assertIsInstance(
            result, ProcessingResult
        )

    def test_document_id_preserved(self):
        result = self.process(document_id=10)

        self.assertEqual(result.document_id, 10)

    def test_user_id_preserved(self):
        result = self.process(user_id=5)

        self.assertEqual(result.user_id, 5)

    def test_ingestion_id_preserved(self):
        result = self.process()

        self.assertEqual(
            result.ingestion_id,
            self.ingestion_id,
        )

    def test_page_count(self):
        result = self.process()

        self.assertEqual(result.page_count, 3)

    def test_chunk_count(self):
        result = self.process()

        self.assertEqual(result.chunk_count, 3)

    def test_vector_count(self):
        result = self.process()

        self.assertEqual(
            self.collection.count(),
            result.chunk_count,
        )

    def test_vector_ids(self):
        result = self.process()

        self.assertEqual(
            result.vector_ids,
            tuple(
                f"{self.ingestion_id}_{i}"
                for i in range(3)
            ),
        )

    def test_vectors_actually_persisted(self):
        result = self.process()

        stored = self.collection.get(
            ids=list(result.vector_ids)
        )

        self.assertEqual(
            set(stored["ids"]),
            set(result.vector_ids),
        )

    def test_page_metadata_preserved(self):
        self.process()

        stored = self.collection.get(
            include=["metadatas"]
        )

        metadata = sorted(
            stored["metadatas"],
            key=lambda item: item["chunk_index"],
        )

        self.assertEqual(
            [m["page_number"] for m in metadata],
            [1, 2, 3],
        )

    def test_ownership_metadata(self):
        self.process(
            user_id=5,
            document_id=10,
        )

        stored = self.collection.get(
            include=["metadatas"]
        )

        for metadata in stored["metadatas"]:
            self.assertEqual(metadata["user_id"], 5)
            self.assertEqual(metadata["document_id"], 10)

    def test_hash_metadata(self):
        self.process()

        stored = self.collection.get(
            include=["metadatas"]
        )

        for metadata in stored["metadatas"]:
            self.assertEqual(
                metadata["sha256_hash"],
                self.sha256_hash,
            )

    def test_blank_page_number_preserved(self):
        path = self.create_pdf(
            ["First page", "", "Third page"],
            filename="blank_page.pdf",
        )

        result = self.process(
            file_path=path,
            sha256_hash=calculate_sha256(path),
        )

        self.assertEqual(result.page_count, 3)
        self.assertEqual(result.chunk_count, 2)

        stored = self.collection.get(
            include=["metadatas"]
        )

        self.assertEqual(
            sorted(
                m["page_number"]
                for m in stored["metadatas"]
            ),
            [1, 3],
        )

    def test_missing_file_rejected(self):
        with self.assertRaises(DocumentProcessingError):
            self.process(
                file_path=self.directory / "missing.pdf"
            )

        self.assertEqual(self.collection.count(), 0)

    def test_incorrect_hash_rejected(self):
        with self.assertRaises(DocumentIntegrityError):
            self.process(sha256_hash="0" * 64)

        self.assertEqual(self.collection.count(), 0)

    def test_tampered_file_rejected(self):
        with self.file_path.open("ab") as file:
            file.write(b"Tampered content")

        with self.assertRaises(DocumentIntegrityError):
            self.process()

        self.assertEqual(self.collection.count(), 0)

    def test_invalid_hash_format(self):
        with self.assertRaises(ValueError):
            self.process(sha256_hash="invalid")

        self.assertEqual(self.collection.count(), 0)

    def test_invalid_document_id(self):
        with self.assertRaises(ValueError):
            self.process(document_id=0)

    def test_invalid_user_id(self):
        with self.assertRaises(ValueError):
            self.process(user_id=-1)

    def test_invalid_ingestion_id(self):
        with self.assertRaises(ValueError):
            self.process(ingestion_id="invalid")

    def test_empty_chunks_rejected(self):
        with patch.object(
            rag_service,
            "chunk_document_pages",
            return_value=[],
        ):
            with self.assertRaises(DocumentProcessingError):
                self.process()

        self.assertEqual(self.collection.count(), 0)

    def test_embedding_failure(self):
        with patch.object(
            rag_service,
            "generate_embeddings",
            side_effect=RuntimeError("Embedding failed"),
        ):
            with self.assertRaises(RuntimeError):
                process_document(
                    file_path=self.file_path,
                    document_id=1,
                    user_id=1,
                    sha256_hash=self.sha256_hash,
                    ingestion_id=self.ingestion_id,
                )

        self.assertEqual(self.collection.count(), 0)

    def test_file_changed_during_processing(self):
        def modify_and_embed(chunks):

            with self.file_path.open("ab") as file:
                file.write(b"Modified during processing")

            return self.mock_embeddings(chunks)

        with patch.object(
            rag_service,
            "generate_embeddings",
            side_effect=modify_and_embed,
        ):
            with self.assertRaises(DocumentIntegrityError):
                process_document(
                    file_path=self.file_path,
                    document_id=1,
                    user_id=1,
                    sha256_hash=self.sha256_hash,
                    ingestion_id=self.ingestion_id,
                )

        self.assertEqual(self.collection.count(), 0)

    def test_vector_storage_failure(self):
        with patch.object(
            rag_service,
            "add_chunks",
            side_effect=RuntimeError("Storage failed"),
        ):
            with self.assertRaises(RuntimeError):
                self.process()

        self.assertEqual(self.collection.count(), 0)

    def test_vector_count_mismatch(self):
        with patch.object(
            rag_service,
            "add_chunks",
            return_value=[],
        ):
            with self.assertRaises(DocumentProcessingError):
                self.process()


if __name__ == "__main__":
    unittest.main(verbosity=2)
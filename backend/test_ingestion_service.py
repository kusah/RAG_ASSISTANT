import unittest
import tempfile

from io import BytesIO
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np
import pymupdf

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database.database import Base
from app.models.user import User
from app.models.document import Document

from app.services import ingestion_service
from app.services import rag_service
from app.services import vector_store

from app.services.ingestion_service import (
    ingest_document,
    DuplicateDocumentError,
)

from app.services.pdf_validation_service import (
    PDFValidationError,
)

from app.services.document_service import (
    EmptyFileError,
    FileSizeLimitError,
)


class TestIngestionService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient()

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.upload_dir = (
            Path(self.temp_dir.name) / "uploads"
        )

        self.engine = create_engine(
            "sqlite:///:memory:"
        )

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        self.addCleanup(self.engine.dispose)

        Base.metadata.create_all(self.engine)

        Session = sessionmaker(bind=self.engine)
        self.db = Session()

        self.addCleanup(self.db.close)

        self.db.add_all([
            User(
                id=1,
                username="user1",
                email="user1@example.com",
                hashed_password="test_hash",
            ),
            User(
                id=2,
                username="user2",
                email="user2@example.com",
                hashed_password="test_hash",
            ),
        ])

        self.db.commit()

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

        patches = [
            patch.object(
                settings,
                "UPLOAD_DIR",
                str(self.upload_dir),
            ),
            patch.object(
                vector_store,
                "collection",
                self.collection,
            ),
            patch.object(
                rag_service,
                "generate_embeddings",
                side_effect=self.mock_embeddings,
            ),
        ]

        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

        self.pdf_bytes = self.create_pdf([
            "Document integrity verification",
            "Secure evidence retrieval",
            "Page-aware document intelligence",
        ])

    @staticmethod
    def create_pdf(pages):

        with pymupdf.open() as document:

            for text in pages:
                page = document.new_page()

                if text:
                    page.insert_text((72, 72), text)

            return document.tobytes()

    @staticmethod
    def mock_embeddings(chunks):

        embeddings = np.zeros(
            (len(chunks), 384),
            dtype=np.float32,
        )

        for i in range(len(chunks)):
            embeddings[i, i % 384] = 1.0

        return embeddings

    def upload(
        self,
        data=None,
        filename="document.pdf",
        user_id=1,
    ):

        if data is None:
            data = self.pdf_bytes

        return ingest_document(
            db=self.db,
            file=BytesIO(data),
            filename=filename,
            user_id=user_id,
        )

    def document_count(self):

        documents = self.db.execute(
            select(Document)
        ).scalars().all()

        return len(documents)

    def file_count(self):

        if not self.upload_dir.exists():
            return 0

        return len([
            path
            for path in self.upload_dir.iterdir()
            if path.is_file()
        ])

    def assert_clean_state(self):

        self.assertEqual(self.document_count(), 0)
        self.assertEqual(self.collection.count(), 0)
        self.assertEqual(self.file_count(), 0)

    # Successful ingestion tests

    def test_successful_ingestion(self):

        document = self.upload()

        self.assertIsInstance(document, Document)
        self.assertEqual(self.document_count(), 1)

    def test_completed_status(self):

        document = self.upload()

        self.assertEqual(
            document.processing_status,
            "completed",
        )

    def test_correct_page_count(self):

        document = self.upload()

        self.assertEqual(document.page_count, 3)

    def test_correct_chunk_count(self):

        document = self.upload()

        self.assertEqual(document.chunk_count, 3)

    def test_vectors_created(self):

        document = self.upload()

        self.assertEqual(
            self.collection.count(),
            document.chunk_count,
        )

    def test_file_exists(self):

        document = self.upload()

        self.assertTrue(
            Path(document.filepath).is_file()
        )

    def test_file_content_preserved(self):

        document = self.upload()

        self.assertEqual(
            Path(document.filepath).read_bytes(),
            self.pdf_bytes,
        )

    def test_file_size_preserved(self):

        document = self.upload()

        self.assertEqual(
            document.file_size,
            len(self.pdf_bytes),
        )

    def test_hash_registered(self):

        import hashlib

        document = self.upload()

        self.assertEqual(
            document.sha256_hash,
            hashlib.sha256(
                self.pdf_bytes
            ).hexdigest(),
        )

    def test_ownership_preserved(self):

        document = self.upload(user_id=2)

        self.assertEqual(document.user_id, 2)

        result = self.collection.get(
            include=["metadatas"]
        )

        for metadata in result["metadatas"]:
            self.assertEqual(metadata["user_id"], 2)

    def test_page_metadata_preserved(self):

        self.upload()

        result = self.collection.get(
            include=["metadatas"]
        )

        self.assertEqual(
            sorted(
                m["page_number"]
                for m in result["metadatas"]
            ),
            [1, 2, 3],
        )

    # Duplicate detection tests

    def test_same_user_duplicate_rejected(self):

        self.upload()

        with self.assertRaises(DuplicateDocumentError):
            self.upload()

        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.collection.count(), 3)
        self.assertEqual(self.file_count(), 1)

    def test_renamed_duplicate_rejected(self):

        self.upload(filename="original.pdf")

        with self.assertRaises(DuplicateDocumentError):
            self.upload(filename="renamed.pdf")

        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.file_count(), 1)

    def test_different_users_same_document(self):

        first = self.upload(user_id=1)
        second = self.upload(user_id=2)

        self.assertNotEqual(first.id, second.id)
        self.assertEqual(
            first.sha256_hash,
            second.sha256_hash,
        )

        self.assertEqual(self.document_count(), 2)
        self.assertEqual(self.collection.count(), 6)
        self.assertEqual(self.file_count(), 2)

    def test_duplicate_preserves_original(self):

        original = self.upload()

        original_path = Path(original.filepath)

        with self.assertRaises(DuplicateDocumentError):
            self.upload()

        self.assertTrue(original_path.is_file())

        self.assertEqual(
            original_path.read_bytes(),
            self.pdf_bytes,
        )

    # Input validation tests

    def test_invalid_pdf_rejected(self):

        with self.assertRaises(PDFValidationError):
            self.upload(data=b"Not a PDF")

        self.assert_clean_state()

    def test_empty_file_rejected(self):

        with self.assertRaises(EmptyFileError):
            self.upload(data=b"")

        self.assert_clean_state()

    def test_oversized_file_rejected(self):

        with patch.object(
            settings,
            "MAX_UPLOAD_SIZE_MB",
            1,
        ):
            with self.assertRaises(FileSizeLimitError):
                self.upload(
                    data=b"A" * (1024 * 1024 + 1)
                )

        self.assert_clean_state()

    def test_blank_pdf_rejected(self):

        data = self.create_pdf(["", ""])

        with self.assertRaises(PDFValidationError):
            self.upload(data=data)

        self.assert_clean_state()

    def test_empty_filename_rejected(self):

        with self.assertRaises(ValueError):
            self.upload(filename="")

        self.assert_clean_state()

    def test_long_filename_rejected(self):

        with self.assertRaises(ValueError):
            self.upload(
                filename="a" * 256 + ".pdf"
            )

        self.assert_clean_state()

    def test_path_traversal_filename_sanitized(self):

        document = self.upload(
            filename="../../secret.pdf"
        )

        self.assertEqual(
            document.filename,
            "secret.pdf",
        )

        self.assertEqual(
            Path(document.filepath).parent,
            self.upload_dir,
        )

    def test_invalid_user_id_rejected(self):

        with self.assertRaises(ValueError):
            self.upload(user_id=0)

        self.assert_clean_state()

    # Failure and rollback tests

    def test_processing_failure_rollback(self):

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Processing failed"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

    def test_embedding_failure_rollback(self):

        with patch.object(
            rag_service,
            "generate_embeddings",
            side_effect=RuntimeError(
                "Embedding failed"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

    def test_vector_failure_rollback(self):

        with patch.object(
            rag_service,
            "add_chunks",
            side_effect=RuntimeError(
                "Vector storage failed"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

    def test_partial_vector_write_cleanup(self):

        original_add_chunks = vector_store.add_chunks

        def write_then_fail(**kwargs):

            original_add_chunks(**kwargs)

            raise RuntimeError(
                "Failure after vector insertion"
            )

        with patch.object(
            rag_service,
            "add_chunks",
            side_effect=write_then_fail,
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

    def test_commit_failure_cleanup(self):

        with patch.object(
            self.db,
            "commit",
            side_effect=RuntimeError(
                "Commit failed"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

    def test_retry_after_failure(self):

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Temporary failure"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload()

        self.assert_clean_state()

        document = self.upload()

        self.assertEqual(
            document.processing_status,
            "completed",
        )

        self.assertEqual(self.document_count(), 1)

    def test_failure_preserves_existing_document(self):

        original = self.upload()

        original_path = Path(original.filepath)

        new_pdf = self.create_pdf([
            "Different document content"
        ])

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Processing failed"
            ),
        ):
            with self.assertRaises(RuntimeError):
                self.upload(data=new_pdf)

        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.collection.count(), 3)
        self.assertEqual(self.file_count(), 1)
        self.assertTrue(original_path.is_file())


if __name__ == "__main__":
    unittest.main(verbosity=2)
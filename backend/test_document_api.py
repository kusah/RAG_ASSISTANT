import unittest
import tempfile
import hashlib

from pathlib import Path
from uuid import uuid4
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import chromadb
import numpy as np
import pymupdf

from jose import jwt
from fastapi.testclient import TestClient

from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app
from app.config import settings
from app.database.database import Base, get_db
from app.models.user import User
from app.models.document import Document

from app.services import vector_store
from app.services import rag_service
from app.services import ingestion_service


class TestDocumentAPI(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.chroma_client = chromadb.EphemeralClient()

    def setUp(self):

        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)

        self.upload_dir = (
            Path(self.temp_dir.name) / "uploads"
        )

        # Isolated database shared across TestClient threads.
        self.engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):
            cursor = connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        self.addCleanup(self.engine.dispose)

        Base.metadata.create_all(self.engine)

        self.Session = sessionmaker(
            bind=self.engine
        )

        with self.Session() as db:

            db.add_all([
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

            db.commit()

        def override_get_db():

            db = self.Session()

            try:
                yield db
            finally:
                db.close()

        original_overrides = (
            app.dependency_overrides.copy()
        )

        def restore_overrides():
            app.dependency_overrides.clear()
            app.dependency_overrides.update(
                original_overrides
            )

        self.addCleanup(restore_overrides)

        app.dependency_overrides[get_db] = (
            override_get_db
        )

        # Isolated vector collection.
        self.collection_name = f"test_{uuid4().hex}"

        self.collection = (
            self.chroma_client.create_collection(
                name=self.collection_name,
                configuration={
                    "hnsw": {"space": "cosine"}
                },
            )
        )

        self.addCleanup(
            self.chroma_client.delete_collection,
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

        self.client = TestClient(app)
        self.addCleanup(self.client.close)

        self.token = self.create_token(
            "user1@example.com"
        )

        self.pdf_bytes = self.create_pdf([
            "Secure document intelligence",
            "SHA-256 integrity verification",
            "Page-aware evidence retrieval",
        ])

    @staticmethod
    def create_token(email, expired=False):

        expiration = datetime.now(timezone.utc)

        if expired:
            expiration -= timedelta(minutes=5)
        else:
            expiration += timedelta(minutes=30)

        return jwt.encode(
            {
                "sub": email,
                "exp": expiration,
            },
            settings.SECRET_KEY,
            algorithm=settings.ALGORITHM,
        )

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
        content_type="application/pdf",
        token=None,
        authenticated=True,
    ):

        if data is None:
            data = self.pdf_bytes

        if token is None:
            token = self.token

        headers = {}

        if authenticated:
            headers["Authorization"] = (
                f"Bearer {token}"
            )

        return self.client.post(
            "/documents/upload",
            headers=headers,
            files={
                "file": (
                    filename,
                    data,
                    content_type,
                )
            },
        )

    def document_count(self):

        with self.Session() as db:

            documents = db.execute(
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

    # Successful upload tests

    def test_valid_upload(self):

        response = self.upload()

        self.assertEqual(
            response.status_code, 201, response.text
        )

    def test_response_schema(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)

        expected_fields = {
            "id",
            "filename",
            "sha256_hash",
            "file_size",
            "mime_type",
            "page_count",
            "chunk_count",
            "processing_status",
            "uploaded_at",
        }

        self.assertEqual(
            set(response.json()),
            expected_fields,
        )

    def test_completed_processing_status(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)

        self.assertEqual(
            response.json()["processing_status"],
            "completed",
        )

    def test_page_and_chunk_counts(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["page_count"], 3)
        self.assertEqual(response.json()["chunk_count"], 3)

    def test_sha256_response(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)

        expected_hash = hashlib.sha256(
            self.pdf_bytes
        ).hexdigest()

        self.assertEqual(
            response.json()["sha256_hash"],
            expected_hash,
        )

    def test_file_size_response(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)

        self.assertEqual(
            response.json()["file_size"],
            len(self.pdf_bytes),
        )

    def test_database_file_vector_consistency(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)
        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.file_count(), 1)
        self.assertEqual(self.collection.count(), 3)

    def test_sensitive_fields_not_exposed(self):

        response = self.upload()

        self.assertEqual(response.status_code, 201)

        data = response.json()

        for field in (
            "filepath",
            "user_id",
            "hashed_password",
            "ingestion_id",
        ):
            self.assertNotIn(field, data)

    # Authentication tests

    def test_missing_authentication(self):

        response = self.upload(
            authenticated=False
        )

        self.assertEqual(response.status_code, 401)
        self.assert_clean_state()

    def test_invalid_token(self):

        response = self.upload(
            token="invalid.jwt.token"
        )

        self.assertEqual(response.status_code, 401)
        self.assert_clean_state()

    def test_expired_token(self):

        token = self.create_token(
            "user1@example.com",
            expired=True,
        )

        response = self.upload(token=token)

        self.assertEqual(response.status_code, 401)
        self.assert_clean_state()

    def test_unknown_user_token(self):

        token = self.create_token(
            "unknown@example.com"
        )

        response = self.upload(token=token)

        self.assertEqual(response.status_code, 401)
        self.assert_clean_state()

    def test_invalid_token_signature(self):

        token = jwt.encode(
            {
                "sub": "user1@example.com",
                "exp": datetime.now(timezone.utc)
                + timedelta(minutes=30),
            },
            uuid4().hex,
            algorithm=settings.ALGORITHM,
        )

        response = self.upload(token=token)

        self.assertEqual(response.status_code, 401)
        self.assert_clean_state()

    # Duplicate and ownership tests

    def test_duplicate_document(self):

        first = self.upload()
        second = self.upload()

        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 409)

        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.file_count(), 1)
        self.assertEqual(self.collection.count(), 3)

    def test_renamed_duplicate(self):

        first = self.upload(
            filename="original.pdf"
        )

        second = self.upload(
            filename="renamed.pdf"
        )

        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 409)
        self.assertEqual(self.document_count(), 1)

    def test_different_users_same_document(self):

        second_token = self.create_token(
            "user2@example.com"
        )

        first = self.upload()

        second = self.upload(
            token=second_token
        )

        self.assertEqual(first.status_code, 201)
        self.assertEqual(second.status_code, 201)

        self.assertNotEqual(
            first.json()["id"],
            second.json()["id"],
        )

        self.assertEqual(self.document_count(), 2)
        self.assertEqual(self.file_count(), 2)
        self.assertEqual(self.collection.count(), 6)

    def test_authenticated_owner_registered(self):

        token = self.create_token(
            "user2@example.com"
        )

        response = self.upload(token=token)

        self.assertEqual(response.status_code, 201)

        with self.Session() as db:

            document = db.get(
                Document,
                response.json()["id"],
            )

            self.assertEqual(document.user_id, 2)

    # Upload validation tests

    def test_empty_file(self):

        response = self.upload(data=b"")

        self.assertEqual(response.status_code, 400)
        self.assert_clean_state()

    def test_oversized_file(self):

        with patch.object(
            settings,
            "MAX_UPLOAD_SIZE_MB",
            1,
        ):

            response = self.upload(
                data=b"A" * (1024 * 1024 + 1)
            )

        self.assertEqual(response.status_code, 413)
        self.assert_clean_state()

    def test_unsupported_mime_type(self):

        response = self.upload(
            content_type="text/plain"
        )

        self.assertEqual(response.status_code, 415)
        self.assert_clean_state()

    def test_fake_pdf(self):

        response = self.upload(
            data=b"This is not a PDF"
        )

        self.assertEqual(response.status_code, 422)
        self.assert_clean_state()

    def test_corrupted_pdf(self):

        response = self.upload(
            data=b"%PDF-1.7\nCorrupted content"
        )

        self.assertEqual(response.status_code, 422)
        self.assert_clean_state()

    def test_blank_pdf(self):

        response = self.upload(
            data=self.create_pdf(["", ""])
        )

        self.assertEqual(response.status_code, 422)
        self.assert_clean_state()

    def test_missing_file(self):

        response = self.client.post(
            "/documents/upload",
            headers={
                "Authorization": f"Bearer {self.token}"
            },
        )

        self.assertEqual(response.status_code, 422)
        self.assert_clean_state()

    def test_long_filename(self):

        response = self.upload(
            filename="a" * 256 + ".pdf"
        )

        self.assertEqual(response.status_code, 400)
        self.assert_clean_state()

    # Failure recovery tests

    def test_internal_processing_failure(self):

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Internal processing failure"
            ),
        ):

            response = self.upload()

        self.assertEqual(response.status_code, 500)
        self.assert_clean_state()

    def test_internal_error_not_exposed(self):

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Sensitive internal error details"
            ),
        ):

            response = self.upload()

        self.assertEqual(response.status_code, 500)

        self.assertEqual(
            response.json()["detail"],
            "Document processing failed.",
        )

        self.assertNotIn(
            "Sensitive internal error details",
            response.text,
        )

        self.assert_clean_state()

    def test_partial_vector_write_cleanup(self):

        original_add = vector_store.add_chunks

        def write_then_fail(**kwargs):

            original_add(**kwargs)

            raise RuntimeError(
                "Failure after vector insertion"
            )

        with patch.object(
            rag_service,
            "add_chunks",
            side_effect=write_then_fail,
        ):

            response = self.upload()

        self.assertEqual(response.status_code, 500)
        self.assert_clean_state()

    def test_retry_after_failure(self):

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Temporary processing failure"
            ),
        ):

            failed = self.upload()

        self.assertEqual(failed.status_code, 500)
        self.assert_clean_state()

        successful = self.upload()

        self.assertEqual(successful.status_code, 201)
        self.assertEqual(self.document_count(), 1)

    def test_failure_preserves_existing_document(self):

        first = self.upload()

        self.assertEqual(first.status_code, 201)

        new_pdf = self.create_pdf([
            "A completely different document"
        ])

        with patch.object(
            ingestion_service,
            "process_document",
            side_effect=RuntimeError(
                "Processing failed"
            ),
        ):

            second = self.upload(data=new_pdf)

        self.assertEqual(second.status_code, 500)
        self.assertEqual(self.document_count(), 1)
        self.assertEqual(self.file_count(), 1)
        self.assertEqual(self.collection.count(), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
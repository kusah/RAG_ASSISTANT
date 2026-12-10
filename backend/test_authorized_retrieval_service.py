import unittest

from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.database import Base
from app.models.user import User
from app.models.document import Document

from app.services import vector_store
from app.services import authorized_retrieval_service

from app.services.page_chunking_service import DocumentChunk

from app.services.authorized_retrieval_service import (
    search_authorized_chunks,
    DocumentAccessError,
)


class TestAuthorizedRetrievalService(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = chromadb.EphemeralClient()

    def setUp(self):

        self.engine = create_engine(
            "sqlite:///:memory:"
        )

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

        self.embedding = np.zeros(
            (1, 384),
            dtype=np.float32,
        )

        self.embedding[0, 0] = 1.0

        patches = [
            patch.object(
                vector_store,
                "collection",
                self.collection,
            ),
            patch.object(
                authorized_retrieval_service,
                "collection",
                self.collection,
            ),
            patch.object(
                authorized_retrieval_service,
                "generate_embeddings",
                return_value=self.embedding,
            ),
        ]

        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)

    def create_document(
        self,
        user_id=1,
        status="completed",
        chunk_count=1,
        page_count=1,
        ingestion_id=None,
    ):

        if ingestion_id is None:
            ingestion_id = uuid4().hex

        document = Document(
            filename="document.pdf",
            filepath=f"uploads/{ingestion_id}.pdf",
            user_id=user_id,
            sha256_hash=uuid4().hex * 2,
            file_size=1024,
            mime_type="application/pdf",
            processing_status=status,
            page_count=page_count,
            chunk_count=chunk_count,
        )

        self.db.add(document)
        self.db.commit()

        return document, ingestion_id

    def add_vector(
        self,
        document,
        ingestion_id,
        **overrides,
    ):

        text = "Secure document evidence"

        data = {
            "chunks": [text],
            "embeddings": self.embedding,
            "document_id": document.id,
            "user_id": document.user_id,
            "sha256_hash": document.sha256_hash,
            "ingestion_id": ingestion_id,
            "page_metadata": [
                DocumentChunk(text, 1, 0, 0)
            ],
        }

        data.update(overrides)

        return vector_store.add_chunks(**data)

    def search(self, **overrides):

        data = {
            "db": self.db,
            "query": "document evidence",
            "user_id": 1,
            "top_k": 10,
        }

        data.update(overrides)

        return search_authorized_chunks(**data)

    def assert_empty(self, result):

        self.assertEqual(result["ids"], [[]])
        self.assertEqual(result["documents"], [[]])
        self.assertEqual(result["metadatas"], [[]])
        self.assertEqual(result["distances"], [[]])

    # Authorized access

    def test_own_completed_document(self):

        document, ingestion_id = self.create_document()

        ids = self.add_vector(document, ingestion_id)

        result = self.search()

        self.assertEqual(result["ids"][0], ids)

    def test_specific_document_access(self):

        document, ingestion_id = self.create_document()

        ids = self.add_vector(document, ingestion_id)

        result = self.search(
            document_id=document.id
        )

        self.assertEqual(result["ids"][0], ids)

    def test_multiple_authorized_documents(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        first_vectors = self.add_vector(first, first_id)
        second_vectors = self.add_vector(second, second_id)

        result = self.search()

        self.assertEqual(
            set(result["ids"][0]),
            set(first_vectors + second_vectors),
        )

    def test_specific_document_filter(self):

        first, first_id = self.create_document()
        second, second_id = self.create_document()

        first_vectors = self.add_vector(first, first_id)
        self.add_vector(second, second_id)

        result = self.search(
            document_id=first.id
        )

        self.assertEqual(
            result["ids"][0],
            first_vectors,
        )

    def test_page_metadata_returned(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        result = self.search()

        metadata = result["metadatas"][0][0]

        self.assertEqual(metadata["page_number"], 1)
        self.assertEqual(metadata["page_chunk_index"], 0)
        self.assertTrue(metadata["has_page_metadata"])

    # User isolation

    def test_other_user_document_excluded(self):

        document, ingestion_id = self.create_document(
            user_id=2
        )

        self.add_vector(document, ingestion_id)

        self.assert_empty(self.search())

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

        result = self.search()

        self.assertEqual(
            result["ids"][0],
            own_vectors,
        )

    # Processing status authorization

    def test_pending_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="pending"
        )

        self.add_vector(document, ingestion_id)

        self.assert_empty(self.search())

    def test_processing_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="processing"
        )

        self.add_vector(document, ingestion_id)

        self.assert_empty(self.search())

    def test_failed_document_excluded(self):

        document, ingestion_id = self.create_document(
            status="failed"
        )

        self.add_vector(document, ingestion_id)

        self.assert_empty(self.search())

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

        self.assert_empty(self.search())

    def test_zero_page_document_excluded(self):

        document, ingestion_id = self.create_document(
            page_count=0
        )

        self.add_vector(document, ingestion_id)

        self.assert_empty(self.search())

    # Orphan and stale vector protection

    def test_orphan_vectors_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        self.db.delete(document)
        self.db.commit()

        self.assertEqual(self.collection.count(), 1)

        self.assert_empty(self.search())

    def test_stale_ingestion_id_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            uuid4().hex,
        )

        self.assert_empty(self.search())

    def test_incorrect_hash_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            sha256_hash="0" * 64,
        )

        self.assert_empty(self.search())

    def test_missing_page_metadata_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            page_metadata=None,
        )

        self.assert_empty(self.search())

    def test_incorrect_vector_owner_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            user_id=2,
        )

        self.assert_empty(self.search())

    def test_incorrect_vector_document_id_excluded(self):

        document, ingestion_id = self.create_document()

        self.add_vector(
            document,
            ingestion_id,
            document_id=999,
        )

        self.assert_empty(self.search())

    def test_invalid_sql_ingestion_identity(self):

        document, ingestion_id = self.create_document(
            ingestion_id="invalid"
        )

        self.assert_empty(self.search())

    def test_reused_document_id_stale_vectors(self):

        document, ingestion_id = self.create_document()

        self.add_vector(document, ingestion_id)

        document_id = document.id

        self.db.delete(document)
        self.db.commit()

        new_ingestion_id = uuid4().hex

        replacement = Document(
            id=document_id,
            filename="replacement.pdf",
            filepath=f"uploads/{new_ingestion_id}.pdf",
            user_id=1,
            sha256_hash="b" * 64,
            file_size=1024,
            mime_type="application/pdf",
            processing_status="completed",
            page_count=1,
            chunk_count=1,
        )

        self.db.add(replacement)
        self.db.commit()

        valid_ids = self.add_vector(
            replacement,
            new_ingestion_id,
        )

        result = self.search()

        self.assertEqual(
            result["ids"][0],
            valid_ids,
        )

    # Input validation

    def test_no_documents(self):

        self.assert_empty(self.search())

    def test_missing_document_denied(self):

        with self.assertRaises(DocumentAccessError):
            self.search(document_id=999)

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

    def test_excessive_top_k(self):

        with self.assertRaises(ValueError):
            self.search(top_k=101)


if __name__ == "__main__":
    unittest.main(verbosity=2)
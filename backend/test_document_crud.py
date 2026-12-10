import unittest

from sqlalchemy import create_engine, event, select, func
from sqlalchemy.orm import sessionmaker
from sqlalchemy.exc import IntegrityError

from app.database.database import Base
from app.models.user import User
from app.models.document import Document

from app.crud.document import (
    create_document,
    get_document_by_hash,
    get_document_by_id,
)

from app.schemas.document import DocumentResponse


class TestDocumentCRUD(unittest.TestCase):

    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:")

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):
            cursor = connection.cursor()
            try:
                cursor.execute("PRAGMA foreign_keys=ON")
            finally:
                cursor.close()

        Base.metadata.create_all(self.engine)

        Session = sessionmaker(bind=self.engine)
        self.db = Session()

        self.addCleanup(self.engine.dispose)
        self.addCleanup(self.db.close)

        user1 = User(
            username="testuser1",
            email="user1@example.com",
            hashed_password="test-placeholder",
        )

        user2 = User(
            username="testuser2",
            email="user2@example.com",
            hashed_password="test-placeholder",
        )

        self.db.add_all([user1, user2])
        self.db.commit()

        self.user1_id = user1.id
        self.user2_id = user2.id

    def create_test_document(self, **overrides):

        data = {
            "filename": "test.pdf",
            "filepath": "test/document.pdf",
            "user_id": self.user1_id,
            "sha256_hash": "a" * 64,
            "file_size": 2048,
            "mime_type": "application/pdf",
            "page_count": 5,
        }

        data.update(overrides)

        return create_document(
            db=self.db,
            **data,
        )

    def test_create_document(self):
        document = self.create_test_document()

        self.assertIsNotNone(document.id)
        self.assertEqual(document.filename, "test.pdf")
        self.assertEqual(document.file_size, 2048)
        self.assertEqual(document.page_count, 5)

    def test_default_processing_status(self):
        document = self.create_test_document()

        self.assertEqual(
            document.processing_status,
            "pending",
        )

        self.assertEqual(document.chunk_count, 0)

    def test_find_document_by_hash(self):
        document = self.create_test_document()

        result = get_document_by_hash(
            self.db,
            self.user1_id,
            "a" * 64,
        )

        self.assertEqual(result.id, document.id)

    def test_missing_hash_returns_none(self):
        result = get_document_by_hash(
            self.db,
            self.user1_id,
            "b" * 64,
        )

        self.assertIsNone(result)

    def test_same_user_duplicate_rejected(self):
        self.create_test_document()
        self.db.commit()

        with self.assertRaises(IntegrityError):
            self.create_test_document()

        self.db.rollback()

    def test_renamed_duplicate_rejected(self):
        self.create_test_document()
        self.db.commit()

        with self.assertRaises(IntegrityError):
            self.create_test_document(
                filename="renamed.pdf",
                filepath="test/renamed.pdf",
            )

        self.db.rollback()

    def test_different_user_same_hash_allowed(self):
        first = self.create_test_document()

        second = self.create_test_document(
            user_id=self.user2_id,
        )

        self.assertNotEqual(first.id, second.id)

        self.assertEqual(
            first.sha256_hash,
            second.sha256_hash,
        )

    def test_same_user_different_hash_allowed(self):
        first = self.create_test_document()

        second = self.create_test_document(
            sha256_hash="b" * 64,
        )

        self.assertNotEqual(first.id, second.id)

    def test_owner_can_access_document(self):
        document = self.create_test_document()

        result = get_document_by_id(
            self.db,
            document.id,
            self.user1_id,
        )

        self.assertEqual(result.id, document.id)

    def test_other_user_cannot_access_document(self):
        document = self.create_test_document()

        result = get_document_by_id(
            self.db,
            document.id,
            self.user2_id,
        )

        self.assertIsNone(result)

    def test_cross_user_hash_isolation(self):
        self.create_test_document()

        result = get_document_by_hash(
            self.db,
            self.user2_id,
            "a" * 64,
        )

        self.assertIsNone(result)

    def test_transaction_rollback(self):
        self.create_test_document()

        self.db.rollback()

        count = self.db.execute(
            select(func.count()).select_from(Document)
        ).scalar_one()

        self.assertEqual(count, 0)

    def test_transaction_commit(self):
        document = self.create_test_document()
        document_id = document.id

        self.db.commit()

        self.db.expire_all()

        result = get_document_by_id(
            self.db,
            document_id,
            self.user1_id,
        )

        self.assertIsNotNone(result)

    def test_invalid_hash_rejected(self):
        with self.assertRaises(ValueError):
            self.create_test_document(
                sha256_hash="invalid-hash",
            )

    def test_invalid_hash_characters_rejected(self):
        with self.assertRaises(ValueError):
            self.create_test_document(
                sha256_hash="z" * 64,
            )

    def test_uppercase_hash_normalized(self):
        document = self.create_test_document(
            sha256_hash="A" * 64,
        )

        self.assertEqual(
            document.sha256_hash,
            "a" * 64,
        )

    def test_invalid_file_size_rejected(self):
        with self.assertRaises(ValueError):
            self.create_test_document(file_size=0)

    def test_invalid_page_count_rejected(self):
        with self.assertRaises(ValueError):
            self.create_test_document(page_count=0)

    def test_invalid_mime_type_rejected(self):
        with self.assertRaises(ValueError):
            self.create_test_document(
                mime_type="image/png",
            )

    def test_response_schema(self):
        document = self.create_test_document()

        response = DocumentResponse.model_validate(
            document
        )

        data = response.model_dump()

        self.assertEqual(data["id"], document.id)
        self.assertEqual(data["processing_status"], "pending")
        self.assertEqual(data["sha256_hash"], "a" * 64)

        self.assertNotIn("filepath", data)
        self.assertNotIn("user_id", data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
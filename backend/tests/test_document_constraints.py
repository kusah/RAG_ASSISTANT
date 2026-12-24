
import os
import sqlite3
import subprocess
import sys
import tempfile
import unittest

from pathlib import Path


BACKEND_DIR = next(
    parent
    for parent in Path(__file__).resolve().parents
    if (parent / "alembic.ini").is_file()
)


class MigratedDatabaseTestCase(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory(
            prefix="veritasrag_db_test_"
        )

        self.addCleanup(self.temp_dir.cleanup)

        self.db_path = (
            Path(self.temp_dir.name) / "integrity_test.db"
        )

        self.database_url = (
            "sqlite:///" + self.db_path.as_posix()
        )

        self.env = os.environ.copy()
        self.env["DATABASE_URL"] = self.database_url

        # Verify isolation before running migrations.
        self.run_python("""
import os
from app.config import settings
from app.database.database import engine

assert settings.DATABASE_URL == os.environ["DATABASE_URL"]
from pathlib import Path
from sqlalchemy.engine import make_url

expected_url = make_url(os.environ["DATABASE_URL"])

assert engine.url.get_backend_name() == "sqlite"

assert Path(engine.url.database).resolve() == (
    Path(expected_url.database).resolve()
), "Database isolation check failed"

engine.dispose()
""")

        subprocess.run(
            [
                sys.executable,
                "-m",
                "alembic",
                "upgrade",
                "head",
            ],
            cwd=BACKEND_DIR,
            env=self.env,
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )

        self.assertTrue(self.db_path.is_file())

    def run_python(self, source):
        result = subprocess.run(
            [sys.executable, "-c", source],
            cwd=BACKEND_DIR,
            env=self.env,
            capture_output=True,
            text=True,
            timeout=60,
        )

        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + "\n" + result.stderr,
        )


class TestDocumentConstraints(MigratedDatabaseTestCase):

    def setUp(self):
        super().setUp()

        self.connection = sqlite3.connect(
            self.db_path
        )

        self.addCleanup(self.connection.close)

        self.connection.execute(
            "PRAGMA foreign_keys = ON"
        )

        self.assertEqual(
            self.connection.execute(
                "PRAGMA foreign_keys"
            ).fetchone()[0],
            1,
        )

        self.user1 = self.create_user("user1")
        self.user2 = self.create_user("user2")

    def create_user(self, username):
        return self.connection.execute(
            """
            INSERT INTO users (
                username,
                email,
                hashed_password
            )
            VALUES (?, ?, ?)
            """,
            (
                username,
                f"{username}@example.com",
                "test-only",
            ),
        ).lastrowid

    def insert_document(self, **overrides):
        data = {
            "filename": "sample.pdf",
            "filepath": "test/sample.pdf",
            "user_id": self.user1,
            "sha256_hash": "a" * 64,
            "file_size": 2048,
            "mime_type": "application/pdf",
            "processing_status": "pending",
            "page_count": 5,
            "chunk_count": 10,
        }

        data.update(overrides)

        columns = ", ".join(data.keys())
        placeholders = ", ".join(
            "?" for _ in data
        )

        return self.connection.execute(
            f"INSERT INTO documents ({columns}) "
            f"VALUES ({placeholders})",
            tuple(data.values()),
        ).lastrowid

    def assert_constraint_failure(
        self,
        expected_error,
        **overrides,
    ):
        with self.assertRaisesRegex(
            sqlite3.IntegrityError,
            expected_error,
        ):
            self.insert_document(**overrides)

    def test_valid_document_insertion(self):
        document_id = self.insert_document()

        self.assertGreater(document_id, 0)

        count = self.connection.execute(
            "SELECT COUNT(*) FROM documents"
        ).fetchone()[0]

        self.assertEqual(count, 1)

    def test_zero_file_size_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_file_size",
            file_size=0,
        )

    def test_negative_file_size_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_file_size",
            file_size=-100,
        )

    def test_invalid_hash_length_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_sha256_length",
            sha256_hash="abc123",
        )

    def test_negative_page_count_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_page_count",
            page_count=-1,
        )

    def test_negative_chunk_count_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_chunk_count",
            chunk_count=-1,
        )

    def test_invalid_processing_status_rejected(self):
        self.assert_constraint_failure(
            "ck_documents_processing_status",
            processing_status="unknown",
        )

    def test_same_user_duplicate_rejected(self):
        self.insert_document()

        self.assert_constraint_failure(
            "UNIQUE constraint failed",
        )

    def test_different_user_same_hash_accepted(self):
        first = self.insert_document()

        second = self.insert_document(
            user_id=self.user2,
        )

        self.assertNotEqual(first, second)

    def test_nonexistent_user_rejected(self):
        self.assert_constraint_failure(
            "FOREIGN KEY constraint failed",
            user_id=-1,
        )

    def test_missing_sha256_hash_rejected(self):
        self.assert_constraint_failure(
            "NOT NULL constraint failed",
            sha256_hash=None,
        )


class TestForeignKeyEnforcement(MigratedDatabaseTestCase):

    def run_engine_test(self, source):
        setup = """
import os

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from app.database.database import engine

from pathlib import Path
from sqlalchemy.engine import make_url

expected_url = make_url(os.environ["DATABASE_URL"])

assert engine.url.get_backend_name() == "sqlite"

assert Path(engine.url.database).resolve() == (
    Path(expected_url.database).resolve()
), "Database isolation check failed"
"""

        wrapped = (
            setup
            + "\ntry:\n"
            + "\n".join(
                "    " + line
                for line in source.strip().splitlines()
            )
            + "\nfinally:\n"
            + "    engine.dispose()\n"
        )

        self.run_python(wrapped)

    def test_foreign_keys_enabled(self):
        self.run_engine_test("""
with engine.connect() as connection:
    result = connection.execute(
        text("PRAGMA foreign_keys")
    ).scalar_one()

    assert result == 1
""")

    def test_no_existing_violations(self):
        self.run_engine_test("""
with engine.connect() as connection:
    violations = connection.execute(
        text("PRAGMA foreign_key_check")
    ).fetchall()

    assert violations == []
""")

    def test_new_connections_enforce_foreign_keys(self):
        self.run_engine_test("""
with engine.connect() as connection:
    assert connection.execute(
        text("PRAGMA foreign_keys")
    ).scalar_one() == 1

engine.dispose()

with engine.connect() as connection:
    assert connection.execute(
        text("PRAGMA foreign_keys")
    ).scalar_one() == 1
""")

    def test_invalid_user_reference_rejected(self):
        self.run_engine_test("""
with engine.connect() as connection:
    transaction = connection.begin()

    try:
        try:
            connection.execute(
                text(
                    "INSERT INTO documents "
                    "(filename, filepath, sha256_hash, "
                    "file_size, mime_type, user_id) "
                    "VALUES (:filename, :filepath, "
                    ":sha256_hash, :file_size, "
                    ":mime_type, :user_id)"
                ),
                {
                    "filename": "fk_test.pdf",
                    "filepath": "test/fk_test.pdf",
                    "sha256_hash": "f" * 64,
                    "file_size": 1024,
                    "mime_type": "application/pdf",
                    "user_id": -1,
                },
            )

        except IntegrityError as error:
            assert (
                "FOREIGN KEY constraint failed"
                in str(error)
            )

        else:
            raise AssertionError(
                "Invalid user reference was accepted."
            )

    finally:
        transaction.rollback()
""")


if __name__ == "__main__":
    unittest.main(verbosity=2)

import unittest

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from app.database.database import engine


class TestForeignKeyEnforcement(unittest.TestCase):

    def test_foreign_keys_enabled(self):
        with engine.connect() as connection:
            result = connection.execute(
                text("PRAGMA foreign_keys")
            ).scalar()

            self.assertEqual(result, 1)

    def test_no_existing_violations(self):
        with engine.connect() as connection:
            violations = connection.execute(
                text("PRAGMA foreign_key_check")
            ).fetchall()

            self.assertEqual(violations, [])

    def test_new_connections_enforce_foreign_keys(self):
        engine.dispose()

        with engine.connect() as connection:
            result = connection.execute(
                text("PRAGMA foreign_keys")
            ).scalar()

            self.assertEqual(result, 1)

    def test_invalid_user_reference_rejected(self):
        with engine.connect() as connection:
            transaction = connection.begin()

            try:
                invalid_user_id = connection.execute(
                    text(
                        "SELECT COALESCE(MAX(id), 0) + 1 "
                        "FROM users"
                    )
                ).scalar_one()

                with self.assertRaises(IntegrityError) as error:
                    connection.execute(
                        text("""
                            INSERT INTO documents (
                                filename,
                                filepath,
                                sha256_hash,
                                file_size,
                                mime_type,
                                user_id
                            )
                            VALUES (
                                :filename,
                                :filepath,
                                :sha256_hash,
                                :file_size,
                                :mime_type,
                                :user_id
                            )
                        """),
                        {
                            "filename": "fk_test.pdf",
                            "filepath": "test/fk_test.pdf",
                            "sha256_hash": "f" * 64,
                            "file_size": 1024,
                            "mime_type": "application/pdf",
                            "user_id": invalid_user_id,
                        },
                    )

                self.assertIn(
                    "FOREIGN KEY constraint failed",
                    str(error.exception),
                )

            finally:
                transaction.rollback()


if __name__ == "__main__":
    unittest.main(verbosity=2)
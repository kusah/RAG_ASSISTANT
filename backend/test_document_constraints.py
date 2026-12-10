import sqlite3
import sys
from pathlib import Path


if len(sys.argv) != 2:
    raise SystemExit("Usage: python test_document_constraints.py <test_db>")

db_path = Path(sys.argv[1]).resolve()

# Safety guard: never test against the original database
if not db_path.name.startswith("integrity_test_"):
    raise SystemExit("Unsafe database: only integrity test DB allowed.")

if not db_path.is_file():
    raise SystemExit("Test database does not exist.")

connection = sqlite3.connect(
    db_path.as_uri() + "?mode=rw",
    uri=True,
)

connection.execute("PRAGMA foreign_keys = ON")

passed = 0
failed = 0


def insert_document(**overrides):
    data = {
        "filename": "sample.pdf",
        "filepath": "test/sample.pdf",
        "user_id": user1,
        "sha256_hash": "a" * 64,
        "file_size": 2048,
        "mime_type": "application/pdf",
        "processing_status": "pending",
        "page_count": 5,
        "chunk_count": 10,
    }

    data.update(overrides)

    columns = ", ".join(data.keys())
    placeholders = ", ".join("?" for _ in data)

    connection.execute(
        f"INSERT INTO documents ({columns}) "
        f"VALUES ({placeholders})",
        tuple(data.values()),
    )


def expect_success(name, **overrides):
    global passed, failed

    try:
        insert_document(**overrides)
        print(f"PASS: {name}")
        passed += 1

    except sqlite3.IntegrityError as error:
        print(f"FAIL: {name} - {error}")
        failed += 1


def expect_failure(name, expected_error, **overrides):
    global passed, failed

    connection.execute("SAVEPOINT constraint_test")

    try:
        insert_document(**overrides)

    except sqlite3.IntegrityError as error:
        if expected_error in str(error):
            print(f"PASS: {name}")
            passed += 1
        else:
            print(f"FAIL: {name} - unexpected error: {error}")
            failed += 1

    else:
        print(f"FAIL: {name} - invalid document accepted")
        failed += 1

    finally:
        connection.execute("ROLLBACK TO constraint_test")
        connection.execute("RELEASE constraint_test")


try:
    connection.execute("BEGIN")

    # Create temporary test users
    user1 = connection.execute(
        """
        INSERT INTO users (username, email, hashed_password)
        VALUES (?, ?, ?)
        """,
        ("constraint_user1", "constraint1@example.com", "test-only"),
    ).lastrowid

    user2 = connection.execute(
        """
        INSERT INTO users (username, email, hashed_password)
        VALUES (?, ?, ?)
        """,
        ("constraint_user2", "constraint2@example.com", "test-only"),
    ).lastrowid

    print("\nDOCUMENT CONSTRAINT TESTS")
    print("-" * 55)

    expect_success("Valid document insertion")

    expect_failure(
        "Zero file size rejected",
        "ck_documents_file_size",
        file_size=0,
        sha256_hash="b" * 64,
    )

    expect_failure(
        "Negative file size rejected",
        "ck_documents_file_size",
        file_size=-100,
        sha256_hash="b" * 64,
    )

    expect_failure(
        "Invalid hash length rejected",
        "ck_documents_sha256_length",
        sha256_hash="abc123",
    )

    expect_failure(
        "Negative page count rejected",
        "ck_documents_page_count",
        page_count=-1,
        sha256_hash="b" * 64,
    )

    expect_failure(
        "Negative chunk count rejected",
        "ck_documents_chunk_count",
        chunk_count=-1,
        sha256_hash="b" * 64,
    )

    expect_failure(
        "Invalid processing status rejected",
        "ck_documents_processing_status",
        processing_status="unknown",
        sha256_hash="b" * 64,
    )

    expect_failure(
        "Same-user duplicate rejected",
        "UNIQUE constraint failed",
    )

    expect_success(
        "Different-user same hash accepted",
        user_id=user2,
    )

    expect_failure(
        "Nonexistent user rejected",
        "FOREIGN KEY constraint failed",
        user_id=-1,
        sha256_hash="c" * 64,
    )

    expect_failure(
        "Missing SHA-256 hash rejected",
        "NOT NULL constraint failed",
        sha256_hash=None,
    )

    print("-" * 55)
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Total:  {passed + failed}")

finally:
    # Remove all temporary test records
    connection.rollback()
    connection.close()

    print("Test transaction rolled back.")

sys.exit(1 if failed else 0)
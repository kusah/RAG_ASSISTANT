import hashlib
import tempfile
import unittest
from pathlib import Path

from app.services.integrity_service import (
    calculate_sha256,
    verify_file_integrity,
)


class TestIntegrityService(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        self.file1 = self.directory / "document1.pdf"
        self.file2 = self.directory / "document2.pdf"
        self.file3 = self.directory / "document3.pdf"

        self.file1.write_bytes(b"Original document content")
        self.file2.write_bytes(b"Original document content")
        self.file3.write_bytes(b"Different document content")

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_hash_length(self):
        result = calculate_sha256(self.file1)
        self.assertEqual(len(result), 64)

    def test_known_sha256(self):
        path = self.directory / "known.txt"
        path.write_bytes(b"abc")

        expected = (
            "ba7816bf8f01cfea414140de5dae2223"
            "b00361a396177a9cb410ff61f20015ad"
        )

        self.assertEqual(calculate_sha256(path), expected)

    def test_identical_files(self):
        self.assertEqual(
            calculate_sha256(self.file1),
            calculate_sha256(self.file2),
        )

    def test_different_files(self):
        self.assertNotEqual(
            calculate_sha256(self.file1),
            calculate_sha256(self.file3),
        )

    def test_valid_file_integrity(self):
        expected_hash = calculate_sha256(self.file1)

        self.assertTrue(
            verify_file_integrity(self.file1, expected_hash)
        )

    def test_tampered_file(self):
        original_hash = calculate_sha256(self.file1)

        self.file1.write_bytes(b"Modified document content")

        self.assertFalse(
            verify_file_integrity(self.file1, original_hash)
        )

    def test_empty_file(self):
        empty_file = self.directory / "empty.pdf"
        empty_file.write_bytes(b"")

        expected = hashlib.sha256(b"").hexdigest()

        self.assertEqual(
            calculate_sha256(empty_file),
            expected,
        )

    def test_invalid_hash_length(self):
        with self.assertRaises(ValueError):
            verify_file_integrity(self.file1, "abc123")

    def test_invalid_hash_characters(self):
        with self.assertRaises(ValueError):
            verify_file_integrity(self.file1, "z" * 64)

    def test_invalid_hash_type(self):
        with self.assertRaises(ValueError):
            verify_file_integrity(self.file1, None)

    def test_missing_file(self):
        missing_file = self.directory / "missing.pdf"

        with self.assertRaises(FileNotFoundError):
            calculate_sha256(missing_file)

    def test_uppercase_hash(self):
        expected_hash = calculate_sha256(self.file1).upper()

        self.assertTrue(
            verify_file_integrity(self.file1, expected_hash)
        )

    def test_large_file(self):
        large_file = self.directory / "large.pdf"
        content = b"VeritasRAG" * 300000

        large_file.write_bytes(content)

        expected = hashlib.sha256(content).hexdigest()

        self.assertEqual(
            calculate_sha256(large_file),
            expected,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
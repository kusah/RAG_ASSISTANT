import hashlib
import io
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from app.config import settings
from app.services.document_service import (
    save_uploaded_document,
    StoredDocument,
    FileSizeLimitError,
    EmptyFileError,
)


class BrokenStream(io.BytesIO):

    def __init__(self, content):
        super().__init__(content)
        self.read_count = 0

    def read(self, size=-1):
        self.read_count += 1

        if self.read_count > 1:
            raise OSError("Simulated stream failure")

        return super().read(size)


class TestDocumentService(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.directory = Path(self.temp_dir.name)

        self.upload_patch = patch.object(
            settings,
            "UPLOAD_DIR",
            str(self.directory),
        )

        self.upload_patch.start()

        self.addCleanup(self.temp_dir.cleanup)
        self.addCleanup(self.upload_patch.stop)

        self.content = b"VeritasRAG document content"

    def test_successful_upload(self):
        result = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertIsInstance(result, StoredDocument)
        self.assertTrue(result.file_path.is_file())

    def test_file_content_preserved(self):
        result = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertEqual(
            result.file_path.read_bytes(),
            self.content,
        )

    def test_correct_file_size(self):
        result = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertEqual(
            result.file_size,
            len(self.content),
        )

    def test_correct_sha256(self):
        result = save_uploaded_document(
            io.BytesIO(self.content)
        )

        expected = hashlib.sha256(
            self.content
        ).hexdigest()

        self.assertEqual(result.sha256_hash, expected)

    def test_fixed_pdf_extension(self):
        result = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertEqual(
            result.file_path.suffix,
            ".pdf",
        )

    def test_unique_filenames(self):
        first = save_uploaded_document(
            io.BytesIO(self.content)
        )

        second = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertNotEqual(
            first.file_path,
            second.file_path,
        )

    def test_identical_content_same_hash(self):
        first = save_uploaded_document(
            io.BytesIO(self.content)
        )

        second = save_uploaded_document(
            io.BytesIO(self.content)
        )

        self.assertEqual(
            first.sha256_hash,
            second.sha256_hash,
        )

    def test_empty_file_rejected(self):
        with self.assertRaises(EmptyFileError):
            save_uploaded_document(io.BytesIO(b""))

    def test_empty_file_cleanup(self):
        with self.assertRaises(EmptyFileError):
            save_uploaded_document(io.BytesIO(b""))

        self.assertEqual(
            list(self.directory.iterdir()),
            [],
        )

    def test_oversized_file_rejected(self):
        with patch.object(
            settings, "MAX_UPLOAD_SIZE_MB", 1
        ):
            content = b"x" * (1024 * 1024 + 1)

            with self.assertRaises(FileSizeLimitError):
                save_uploaded_document(
                    io.BytesIO(content)
                )

    def test_oversized_file_cleanup(self):
        with patch.object(
            settings, "MAX_UPLOAD_SIZE_MB", 1
        ):
            content = b"x" * (1024 * 1024 + 1)

            with self.assertRaises(FileSizeLimitError):
                save_uploaded_document(
                    io.BytesIO(content)
                )

        self.assertEqual(
            list(self.directory.iterdir()),
            [],
        )

    def test_exact_size_limit_accepted(self):
        with patch.object(
            settings, "MAX_UPLOAD_SIZE_MB", 1
        ):
            content = b"x" * (1024 * 1024)

            result = save_uploaded_document(
                io.BytesIO(content)
            )

            self.assertEqual(
                result.file_size,
                1024 * 1024,
            )

    def test_multichunk_upload(self):
        content = b"VeritasRAG" * 300000

        result = save_uploaded_document(
            io.BytesIO(content)
        )

        self.assertEqual(
            result.file_path.read_bytes(),
            content,
        )

        self.assertEqual(
            result.sha256_hash,
            hashlib.sha256(content).hexdigest(),
        )

    def test_stream_failure_cleanup(self):
        stream = BrokenStream(self.content)

        with self.assertRaises(OSError):
            save_uploaded_document(stream)

        self.assertEqual(
            list(self.directory.iterdir()),
            [],
        )

    def test_upload_directory_creation(self):
        nested_directory = self.directory / "new" / "pdfs"

        with patch.object(
            settings,
            "UPLOAD_DIR",
            str(nested_directory),
        ):
            result = save_uploaded_document(
                io.BytesIO(self.content)
            )

        self.assertTrue(nested_directory.is_dir())

        self.assertEqual(
            result.file_path.parent,
            nested_directory,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
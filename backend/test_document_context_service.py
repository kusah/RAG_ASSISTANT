import unittest

from dataclasses import replace
from unittest.mock import MagicMock

from app.services.document_context_service import (
    normalize_document_title,
    build_document_contexts,
)

from app.services.hybrid_retrieval_service import (
    HybridRetrievalResult,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


class TestDocumentTitleNormalization(unittest.TestCase):

    def test_normal_filename(self):
        self.assertEqual(
            normalize_document_title("Python.pdf"),
            "Python",
        )

    def test_underscore_normalization(self):
        self.assertEqual(
            normalize_document_title("Machine_Learning.pdf"),
            "Machine Learning",
        )

    def test_hyphen_normalization(self):
        self.assertEqual(
            normalize_document_title("Deep-Learning.pdf"),
            "Deep Learning",
        )

    def test_unicode_dash(self):
        self.assertEqual(
            normalize_document_title("AI \u2013 Developer.pdf"),
            "AI Developer",
        )

    def test_windows_path(self):
        self.assertEqual(
            normalize_document_title(
                r"C:\uploads\Python.pdf"
            ),
            "Python",
        )

    def test_linux_path(self):
        self.assertEqual(
            normalize_document_title(
                "/uploads/Python.pdf"
            ),
            "Python",
        )

    def test_whitespace_normalization(self):
        self.assertEqual(
            normalize_document_title(
                "  Machine   Learning  .pdf"
            ),
            "Machine Learning",
        )

    def test_control_characters(self):
        self.assertEqual(
            normalize_document_title(
                "Python\x00Tutorial.pdf"
            ),
            "Python Tutorial",
        )

    def test_unicode_normalization(self):
        self.assertEqual(
            normalize_document_title(
                "\uff21\uff29.pdf"
            ),
            "AI",
        )

    def test_maximum_length(self):
        self.assertEqual(
            len(normalize_document_title(
                "a" * 300 + ".pdf"
            )),
            200,
        )

    def test_invalid_filename_type(self):
        with self.assertRaises(TypeError):
            normalize_document_title(None)

    def test_empty_filename(self):
        self.assertEqual(
            normalize_document_title(""),
            "",
        )


class TestDocumentContextService(unittest.TestCase):

    def setUp(self):

        self.db = MagicMock()

        self.document = MagicMock()
        self.document.id = 1
        self.document.user_id = 1
        self.document.filename = "AI_Developer_Intern.pdf"
        self.document.sha256_hash = "a" * 64
        self.document.filepath = (
            "uploads/" + "b" * 32 + ".pdf"
        )
        self.document.processing_status = "completed"
        self.document.page_count = 2
        self.document.chunk_count = 4

        self.db.execute.return_value.scalars.return_value.all.return_value = [
            self.document
        ]

        self.candidate = HybridRetrievalResult(
            chunk_id="chunk_1",
            text="Required technical skills include Python.",
            metadata={
                "user_id": 1,
                "document_id": 1,
                "sha256_hash": "a" * 64,
                "ingestion_id": "b" * 32,
                "page_number": 1,
                "chunk_index": 0,
                "has_page_metadata": True,
            },
            score=0.03,
            rank=1,
            source_ranks={
                "vector": 1,
                "bm25": 1,
            },
            vector_distance=0.4,
            bm25_score=2.0,
        )

    def build(self, candidates=None, user_id=1):

        if candidates is None:
            candidates = [self.candidate]

        return build_document_contexts(
            db=self.db,
            user_id=user_id,
            candidates=candidates,
        )

    def change_metadata(self, **changes):

        metadata = dict(self.candidate.metadata)
        metadata.update(changes)

        return replace(
            self.candidate,
            metadata=metadata,
        )

    # Context correctness

    def test_valid_context(self):
        self.assertEqual(
            self.build(),
            {"chunk_1": "AI Developer Intern"},
        )

    def test_multiple_chunks_same_document(self):

        second = replace(
            self.candidate,
            chunk_id="chunk_2",
        )

        results = self.build(
            [self.candidate, second]
        )

        self.assertEqual(
            results,
            {
                "chunk_1": "AI Developer Intern",
                "chunk_2": "AI Developer Intern",
            },
        )

    def test_multiple_documents(self):

        second_document = MagicMock()
        second_document.id = 2
        second_document.user_id = 1
        second_document.filename = "Python_Tutorial.pdf"
        second_document.sha256_hash = "c" * 64
        second_document.filepath = (
            "uploads/" + "d" * 32 + ".pdf"
        )

        self.db.execute.return_value.scalars.return_value.all.return_value = [
            self.document,
            second_document,
        ]

        second_candidate = replace(
            self.change_metadata(
                document_id=2,
                sha256_hash="c" * 64,
                ingestion_id="d" * 32,
            ),
            chunk_id="chunk_2",
        )

        results = self.build(
            [self.candidate, second_candidate]
        )

        self.assertEqual(
            results,
            {
                "chunk_1": "AI Developer Intern",
                "chunk_2": "Python Tutorial",
            },
        )

    def test_single_database_query(self):

        second = replace(
            self.candidate,
            chunk_id="chunk_2",
        )

        self.build([self.candidate, second])

        self.db.execute.assert_called_once()

    def test_empty_candidates(self):

        self.assertEqual(self.build([]), {})

        self.db.execute.assert_not_called()

    def test_original_evidence_unchanged(self):

        original_text = self.candidate.text
        original_metadata = dict(
            self.candidate.metadata
        )

        self.build()

        self.assertEqual(
            self.candidate.text,
            original_text,
        )

        self.assertEqual(
            self.candidate.metadata,
            original_metadata,
        )

    # Authorization and metadata consistency

    def test_cross_user_candidate_rejected(self):

        candidate = self.change_metadata(user_id=2)

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

        self.db.execute.assert_not_called()

    def test_missing_owner_rejected(self):

        candidate = self.change_metadata(user_id=None)

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_boolean_owner_rejected(self):

        candidate = self.change_metadata(user_id=True)

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_unavailable_document_rejected(self):

        self.db.execute.return_value.scalars.return_value.all.return_value = []

        with self.assertRaises(DocumentAccessError):
            self.build()

    def test_sha256_mismatch_rejected(self):

        candidate = self.change_metadata(
            sha256_hash="c" * 64
        )

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_missing_sha256_rejected(self):

        candidate = self.change_metadata(
            sha256_hash=None
        )

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_ingestion_id_mismatch_rejected(self):

        candidate = self.change_metadata(
            ingestion_id="c" * 32
        )

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_missing_ingestion_id_rejected(self):

        candidate = self.change_metadata(
            ingestion_id=None
        )

        with self.assertRaises(DocumentAccessError):
            self.build([candidate])

    def test_partial_document_availability_rejected(self):

        second = replace(
            self.change_metadata(document_id=2),
            chunk_id="chunk_2",
        )

        with self.assertRaises(DocumentAccessError):
            self.build([self.candidate, second])

    # Input validation

    def test_invalid_user_id(self):

        for value in [0, -1, True, "1", None]:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):
                    self.build(user_id=value)

    def test_invalid_candidate_container(self):

        with self.assertRaises(TypeError):
            self.build(candidates="invalid")

    def test_excessive_candidates(self):

        with self.assertRaises(ValueError):
            self.build([self.candidate] * 101)

    def test_invalid_candidate_type(self):

        with self.assertRaises(TypeError):
            self.build(["invalid"])

    def test_empty_chunk_id(self):

        candidate = replace(
            self.candidate,
            chunk_id="",
        )

        with self.assertRaises(ValueError):
            self.build([candidate])

    def test_duplicate_chunk_id(self):

        with self.assertRaises(ValueError):
            self.build([
                self.candidate,
                self.candidate,
            ])

    def test_invalid_metadata(self):

        candidate = replace(
            self.candidate,
            metadata=None,
        )

        with self.assertRaises(ValueError):
            self.build([candidate])

    def test_invalid_document_id(self):

        for value in [0, -1, True, "1", None]:

            with self.subTest(value=value):

                candidate = self.change_metadata(
                    document_id=value
                )

                with self.assertRaises(ValueError):
                    self.build([candidate])

    def test_database_failure_propagates(self):

        self.db.execute.side_effect = RuntimeError(
            "Database unavailable"
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Database unavailable",
        ):
            self.build()


if __name__ == "__main__":

    unittest.main(verbosity=2)
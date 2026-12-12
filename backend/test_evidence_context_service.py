import json
import unittest

from dataclasses import replace
from uuid import uuid4

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.database.database import Base
from app.models.user import User
from app.models.document import Document

from app.services.reranking_service import (
    RerankedResult,
)

from app.services.evidence_context_service import (
    build_evidence_context,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


class TestEvidenceContextService(unittest.TestCase):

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

        self.document = self.create_document()

        self.candidate = self.make_candidate(
            self.document
        )

    def create_document(
        self,
        user_id=1,
        status="completed",
        filename="research.pdf",
    ):

        ingestion_id = uuid4().hex

        document = Document(
            filename=filename,
            filepath=f"uploads/{ingestion_id}.pdf",
            sha256_hash=uuid4().hex * 2,
            file_size=1024,
            mime_type="application/pdf",
            processing_status=status,
            page_count=3,
            chunk_count=5,
            user_id=user_id,
        )

        self.db.add(document)

        self.db.commit()

        return document

    def make_candidate(
        self,
        document,
        chunk_index=0,
        page_number=1,
        rank=1,
        text="FastAPI provides the backend.",
    ):

        ingestion_id = (
            document.filepath
            .split("/")[-1]
            .removesuffix(".pdf")
        )

        return RerankedResult(
            chunk_id=f"{ingestion_id}_{chunk_index}",
            text=text,
            metadata={
                "user_id": document.user_id,
                "document_id": document.id,
                "page_number": page_number,
                "chunk_index": chunk_index,
                "has_page_metadata": True,
                "sha256_hash": document.sha256_hash,
                "ingestion_id": ingestion_id,
            },
            rank=rank,
            reranker_score=8.5,
            hybrid_rank=rank,
            hybrid_score=0.03,
            source_ranks={
                "vector": rank,
                "bm25": rank,
            },
            vector_distance=0.3,
            bm25_score=2.0,
        )

    def build(self, candidates=None, **overrides):

        arguments = {
            "db": self.db,
            "user_id": 1,
            "candidates": (
                [self.candidate]
                if candidates is None
                else candidates
            ),
        }

        arguments.update(overrides)

        return build_evidence_context(**arguments)

    def change_metadata(self, **overrides):

        return replace(
            self.candidate,
            metadata={
                **self.candidate.metadata,
                **overrides,
            },
        )

    # Basic functionality

    def test_empty_context(self):

        result = self.build([])

        self.assertEqual(result.evidence_count, 0)
        self.assertEqual(result.total_characters, 0)
        self.assertEqual(result.omitted_chunks, 0)
        self.assertEqual(result.to_json(), "[]")

    def test_valid_evidence(self):

        result = self.build()

        self.assertEqual(result.evidence_count, 1)

        item = result.items[0]

        self.assertEqual(item.evidence_id, "E1")
        self.assertEqual(item.document_id, self.document.id)
        self.assertEqual(item.document_name, "research.pdf")
        self.assertEqual(item.page_number, 1)
        self.assertEqual(item.chunk_index, 0)
        self.assertEqual(item.text, self.candidate.text)
        self.assertEqual(item.chunk_id, self.candidate.chunk_id)
        self.assertEqual(item.reranker_score, 8.5)

    def test_json_serialization(self):

        result = self.build()

        data = json.loads(result.to_json())

        self.assertEqual(len(data), 1)
        self.assertEqual(data[0]["evidence_id"], "E1")
        self.assertEqual(data[0]["text"], self.candidate.text)

    def test_original_text_preserved(self):

        text = "  Original evidence.\nSecond line.  "

        candidate = replace(
            self.candidate,
            text=text,
        )

        result = self.build([candidate])

        self.assertEqual(result.items[0].text, text)
        self.assertEqual(result.total_characters, len(text))

    def test_unicode_evidence(self):

        text = "Evidence: café, α, 数据"

        candidate = replace(
            self.candidate,
            text=text,
        )

        result = self.build([candidate])

        self.assertEqual(
            json.loads(result.to_json())[0]["text"],
            text,
        )

    def test_trusted_document_filename(self):

        candidate = self.change_metadata(
            document_name="forged.pdf"
        )

        result = self.build([candidate])

        self.assertEqual(
            result.items[0].document_name,
            "research.pdf",
        )

    # Evidence ordering and budgets

    def test_rank_order(self):

        second = self.make_candidate(
            self.document,
            chunk_index=1,
            rank=2,
        )

        result = self.build([
            second,
            self.candidate,
        ])

        self.assertEqual(
            result.items[0].chunk_id,
            self.candidate.chunk_id,
        )

        self.assertEqual(
            result.items[1].chunk_id,
            second.chunk_id,
        )

        self.assertEqual(
            [item.evidence_id for item in result.items],
            ["E1", "E2"],
        )

    def test_max_chunks(self):

        second = self.make_candidate(
            self.document,
            chunk_index=1,
            rank=2,
        )

        result = self.build(
            [self.candidate, second],
            max_chunks=1,
        )

        self.assertEqual(result.evidence_count, 1)
        self.assertEqual(result.omitted_chunks, 1)

    def test_exact_character_budget(self):

        result = self.build(
            max_characters=len(self.candidate.text)
        )

        self.assertEqual(result.evidence_count, 1)

    def test_oversized_chunk_skipped(self):

        candidate = replace(
            self.candidate,
            text="x" * 100,
        )

        result = self.build(
            [candidate],
            max_characters=50,
        )

        self.assertEqual(result.evidence_count, 0)
        self.assertEqual(result.omitted_chunks, 1)
        self.assertEqual(result.total_characters, 0)

    def test_smaller_chunk_selected_after_oversized(self):

        first = replace(
            self.candidate,
            text="x" * 100,
        )

        second = self.make_candidate(
            self.document,
            chunk_index=1,
            rank=2,
            text="Short evidence.",
        )

        result = self.build(
            [first, second],
            max_characters=50,
        )

        self.assertEqual(result.evidence_count, 1)
        self.assertEqual(result.omitted_chunks, 1)
        self.assertEqual(result.items[0].evidence_id, "E1")
        self.assertEqual(result.items[0].chunk_id, second.chunk_id)

    def test_combined_character_budget(self):

        first = replace(
            self.candidate,
            text="a" * 30,
        )

        second = self.make_candidate(
            self.document,
            chunk_index=1,
            rank=2,
            text="b" * 30,
        )

        result = self.build(
            [first, second],
            max_characters=50,
        )

        self.assertEqual(result.evidence_count, 1)
        self.assertEqual(result.total_characters, 30)
        self.assertEqual(result.omitted_chunks, 1)

    def test_multiple_documents(self):

        second_document = self.create_document(
            filename="second.pdf"
        )

        second = self.make_candidate(
            second_document,
            rank=2,
        )

        result = self.build([
            self.candidate,
            second,
        ])

        self.assertEqual(result.evidence_count, 2)

        self.assertEqual(
            result.items[1].document_name,
            "second.pdf",
        )

    # Authorization

    def test_cross_user_document(self):

        document = self.create_document(user_id=2)

        candidate = self.make_candidate(document)

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_forged_owner_metadata(self):

        document = self.create_document(user_id=2)

        candidate = self.make_candidate(document)

        candidate = replace(
            candidate,
            metadata={
                **candidate.metadata,
                "user_id": 1,
            },
        )

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_nonexistent_document(self):

        candidate = self.change_metadata(
            document_id=999999
        )

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_incomplete_document_statuses(self):

        for status in [
            "pending",
            "processing",
            "failed",
        ]:

            with self.subTest(status=status):

                document = self.create_document(
                    status=status
                )

                candidate = self.make_candidate(document)

                with self.assertRaises(DocumentAccessError):

                    self.build([candidate])

    def test_document_status_changed_after_retrieval(self):

        self.document.processing_status = "failed"

        self.db.commit()

        with self.assertRaises(DocumentAccessError):

            self.build()

    def test_deleted_document(self):

        self.db.delete(self.document)

        self.db.commit()

        with self.assertRaises(DocumentAccessError):

            self.build()

    def test_unauthorized_omitted_candidate_rejected(self):

        document = self.create_document(user_id=2)

        second = self.make_candidate(
            document,
            rank=2,
        )

        with self.assertRaises(DocumentAccessError):

            self.build(
                [self.candidate, second],
                max_chunks=1,
            )

    # Evidence provenance

    def test_wrong_hash(self):

        candidate = self.change_metadata(
            sha256_hash="a" * 64
        )

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_wrong_ingestion_id(self):

        candidate = self.change_metadata(
            ingestion_id="b" * 32
        )

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_wrong_chunk_id(self):

        candidate = replace(
            self.candidate,
            chunk_id="forged_chunk",
        )

        with self.assertRaises(DocumentAccessError):

            self.build([candidate])

    def test_missing_page_metadata(self):

        candidate = self.change_metadata(
            has_page_metadata=False
        )

        with self.assertRaises(ValueError):

            self.build([candidate])

    def test_invalid_page_number(self):

        for page in [0, -1, 4, True, "1"]:

            with self.subTest(page=page):

                candidate = self.change_metadata(
                    page_number=page
                )

                with self.assertRaises(ValueError):

                    self.build([candidate])

    def test_invalid_chunk_index(self):

        for index in [-1, True, "0"]:

            with self.subTest(index=index):

                candidate = self.change_metadata(
                    chunk_index=index
                )

                with self.assertRaises(ValueError):

                    self.build([candidate])

    def test_chunk_index_out_of_bounds(self):

        candidate = self.make_candidate(
            self.document,
            chunk_index=5,
        )

        with self.assertRaises(ValueError):

            self.build([candidate])

    # Defensive validation

    def test_duplicate_chunk_id(self):

        with self.assertRaises(ValueError):

            self.build([
                self.candidate,
                self.candidate,
            ])

    def test_duplicate_rank(self):

        second = self.make_candidate(
            self.document,
            chunk_index=1,
            rank=1,
        )

        with self.assertRaises(ValueError):

            self.build([
                self.candidate,
                second,
            ])

    def test_duplicate_evidence_key(self):

        second = replace(
            self.candidate,
            chunk_id="different_chunk_id",
            rank=2,
        )

        with self.assertRaises(ValueError):

            self.build([
                self.candidate,
                second,
            ])

    def test_invalid_reranker_score(self):

        for score in [
            float("nan"),
            float("inf"),
            float("-inf"),
            True,
            "8.5",
        ]:

            with self.subTest(score=score):

                candidate = replace(
                    self.candidate,
                    reranker_score=score,
                )

                with self.assertRaises(ValueError):

                    self.build([candidate])

    def test_invalid_evidence_text(self):

        for text in ["", " ", None, 123]:

            with self.subTest(text=text):

                candidate = replace(
                    self.candidate,
                    text=text,
                )

                with self.assertRaises(ValueError):

                    self.build([candidate])

    def test_invalid_user_id(self):

        for user_id in [0, -1, True, "1", None]:

            with self.subTest(user_id=user_id):

                with self.assertRaises(ValueError):

                    self.build(user_id=user_id)

    def test_invalid_max_chunks(self):

        for limit in [0, -1, True, 21, "5"]:

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):

                    self.build(max_chunks=limit)

    def test_invalid_character_budget(self):

        for limit in [0, -1, True, 50001, "100"]:

            with self.subTest(limit=limit):

                with self.assertRaises(ValueError):

                    self.build(max_characters=limit)

    def test_invalid_candidate_type(self):

        with self.assertRaises(TypeError):

            self.build([{"text": "invalid"}])

    def test_too_many_candidates(self):

        with self.assertRaises(ValueError):

            self.build([self.candidate] * 101)


if __name__ == "__main__":
    unittest.main(verbosity=2)
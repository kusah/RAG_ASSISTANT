
import hashlib
import tempfile
import unittest

from io import BytesIO
from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

import chromadb
import numpy as np
import pymupdf
import torch

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from app.config import settings
from app.database.database import Base
from app.models.user import User
from app.models.document import Document

from app.schemas.answer import AnswerClaim, GeneratedAnswer

from app.services.ingestion_service import ingest_document
from app.services.verified_qa_service import answer_question
from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)


SERVICE = "app.services.verified_qa_service"

PDF_LIMIT = "The maximum PDF upload size is 25 MB."
AUTH_POLICY = "Users must authenticate before uploading documents."
PRIVATE_TEXT = "The confidential project budget is 90000 dollars."

QUESTION = "What is the maximum PDF upload size?"


class TestFullPipelineIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        original_threads = torch.get_num_threads()

        cls.addClassCleanup(
            torch.set_num_threads,
            original_threads,
        )

        torch.set_num_threads(2)

        cls.client = chromadb.EphemeralClient()

    def setUp(self):

        # 1. Isolated PDF storage

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(self.temp_dir.cleanup)

        self.upload_dir = (
            Path(self.temp_dir.name) / "uploads"
        )

        # 2. Isolated SQLite database

        self.engine = create_engine(
            "sqlite:///:memory:"
        )

        self.addCleanup(self.engine.dispose)

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):

            cursor = connection.cursor()

            cursor.execute("PRAGMA foreign_keys=ON")

            cursor.close()

        Base.metadata.create_all(self.engine)

        Session = sessionmaker(bind=self.engine)

        self.db = Session()

        self.addCleanup(self.db.close)

        # 3. Independent test users

        self.db.add_all([
            User(
                id=1,
                username="integration_user1",
                email="integration1@example.com",
                hashed_password="test_hash",
            ),
            User(
                id=2,
                username="integration_user2",
                email="integration2@example.com",
                hashed_password="test_hash",
            ),
        ])

        self.db.commit()

        # 4. Isolated ChromaDB collection

        self.collection_name = (
            f"test_pipeline_{uuid4().hex}"
        )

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

        # 5. Redirect storage operations

        patches = [
            patch.object(
                settings,
                "UPLOAD_DIR",
                str(self.upload_dir),
            ),
            patch(
                "app.services.vector_store.collection",
                self.collection,
            ),
            patch(
                "app.services.authorized_retrieval_service.collection",
                self.collection,
            ),
            patch(
                "app.services.authorized_bm25_service.collection",
                self.collection,
            ),
            patch(
                "app.services.retrieval_service.collection",
                self.collection,
            ),
        ]

        for patcher in patches:

            patcher.start()

            self.addCleanup(patcher.stop)

    @staticmethod
    def create_pdf(pages):

        with pymupdf.open() as document:

            for text in pages:

                page = document.new_page()

                page.insert_text((72, 72), text)

            return document.tobytes()

    def upload(
        self,
        pages,
        filename="policy.pdf",
        user_id=1,
    ):

        pdf_bytes = self.create_pdf(pages)

        document = ingest_document(
            db=self.db,
            file=BytesIO(pdf_bytes),
            filename=filename,
            user_id=user_id,
        )

        return document, pdf_bytes

    def evaluate(
        self,
        claim,
        evidence_text,
        query=QUESTION,
        user_id=1,
        document_id=None,
    ):

        # Mock only structured LLM generation.
        # Evidence IDs come from actual retrieval.

        def fake_generation(query, context):

            matching_evidence = [
                item
                for item in context.items
                if evidence_text in item.text
            ]

            self.assertTrue(
                matching_evidence,
                "Expected evidence was not retrieved.",
            )

            return GeneratedAnswer(
                status="answered",
                claims=[
                    AnswerClaim(
                        claim=claim,
                        evidence_ids=[
                            matching_evidence[0].evidence_id
                        ],
                    )
                ],
            )

        with patch(
            f"{SERVICE}.generate_structured_answer",
            side_effect=fake_generation,
        ) as generator:

            response = answer_question(
                db=self.db,
                query=query,
                user_id=user_id,
                document_id=document_id,
            )

            generator.assert_called_once()

        print(
            f"\nStatus: {response.answer.status}"
            f"\nEvidence: {len(response.evidence)}"
            f"\nSupported: {response.answer.supported_count}"
            f"\nRejected: {response.answer.rejected_count}"
            f"\nPipeline: {response.timings.total_ms:.2f} ms"
        )

        return response

    # T01: Actual PDF ingestion

    def test_actual_pdf_ingestion(self):

        document, pdf_bytes = self.upload([
            PDF_LIMIT,
            AUTH_POLICY,
        ])

        self.assertIsInstance(document, Document)

        self.assertEqual(
            document.processing_status,
            "completed",
        )

        self.assertEqual(document.page_count, 2)

        self.assertEqual(document.chunk_count, 2)

        self.assertEqual(self.collection.count(), 2)

        self.assertEqual(
            document.sha256_hash,
            hashlib.sha256(pdf_bytes).hexdigest(),
        )

        self.assertEqual(
            Path(document.filepath).read_bytes(),
            pdf_bytes,
        )

        self.assertEqual(
            Path(document.filepath).parent,
            self.upload_dir,
        )

        stored = self.collection.get(
            include=["embeddings", "metadatas"]
        )

        embeddings = np.asarray(stored["embeddings"])

        self.assertEqual(embeddings.shape, (2, 384))

        self.assertTrue(np.isfinite(embeddings).all())

        np.testing.assert_allclose(
            np.linalg.norm(embeddings, axis=1),
            np.ones(2),
            atol=1e-5,
        )

        self.assertEqual(
            sorted(
                item["page_number"]
                for item in stored["metadatas"]
            ),
            [1, 2],
        )

    # T02: Supported claim

    def test_supported_claim_verified(self):

        self.upload([PDF_LIMIT])

        response = self.evaluate(
            claim=PDF_LIMIT,
            evidence_text=PDF_LIMIT,
        )

        self.assertEqual(
            response.answer.status,
            "verified",
        )

        self.assertEqual(
            response.answer.supported_count,
            1,
        )

        self.assertEqual(
            response.answer.support_ratio,
            1.0,
        )

    # T03: Contradicted numerical claim

    def test_incorrect_numerical_claim_rejected(self):

        self.upload([PDF_LIMIT])

        response = self.evaluate(
            claim="The maximum PDF upload size is 50 MB.",
            evidence_text=PDF_LIMIT,
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer.rejected_count,
            1,
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "contradicted",
        )

    # T04: Unsupported claim

    def test_unsupported_claim_rejected(self):

        self.upload([AUTH_POLICY])

        response = self.evaluate(
            claim="The system supports Excel file uploads.",
            evidence_text=AUTH_POLICY,
            query="What file formats does the system support?",
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "unsupported",
        )

    # T05: Page-level citation

    def test_page_level_citation(self):

        document, _ = self.upload([
            AUTH_POLICY,
            PDF_LIMIT,
        ])

        response = self.evaluate(
            claim=PDF_LIMIT,
            evidence_text=PDF_LIMIT,
        )

        claim = response.answer.supported_claims[0]

        cited_ids = {
            result.evidence_id
            for result in claim.evidence_results
        }

        cited_evidence = [
            item
            for item in response.evidence
            if item.evidence_id in cited_ids
        ]

        self.assertEqual(len(cited_evidence), 1)

        evidence = cited_evidence[0]

        self.assertEqual(evidence.document_id, document.id)

        self.assertEqual(evidence.page_number, 2)

        self.assertEqual(evidence.document_name, "policy.pdf")

    # T06: Cross-user explicit access

    def test_cross_user_explicit_access_denied(self):

        document, _ = self.upload(
            [PRIVATE_TEXT],
            user_id=2,
        )

        with patch(
            f"{SERVICE}.generate_structured_answer"
        ) as generator:

            with self.assertRaises(DocumentAccessError):

                answer_question(
                    db=self.db,
                    query="What is the confidential budget?",
                    user_id=1,
                    document_id=document.id,
                )

            generator.assert_not_called()

    # T07: Cross-user global retrieval

    def test_cross_user_global_search_isolated(self):

        own_document, _ = self.upload(
            [PDF_LIMIT],
            filename="own_policy.pdf",
            user_id=1,
        )

        foreign_document, _ = self.upload(
            [PRIVATE_TEXT],
            filename="private.pdf",
            user_id=2,
        )

        response = self.evaluate(
            claim=PDF_LIMIT,
            evidence_text=PDF_LIMIT,
        )

        evidence_document_ids = {
            item.document_id
            for item in response.evidence
        }

        self.assertEqual(
            evidence_document_ids,
            {own_document.id},
        )

        self.assertNotIn(
            foreign_document.id,
            evidence_document_ids,
        )

        for item in response.evidence:

            self.assertNotIn(PRIVATE_TEXT, item.text)

    # T08: Document-specific retrieval

    def test_document_specific_retrieval(self):

        selected, _ = self.upload(
            [PDF_LIMIT],
            filename="upload_policy.pdf",
        )

        other, _ = self.upload(
            [AUTH_POLICY],
            filename="authentication.pdf",
        )

        response = self.evaluate(
            claim=PDF_LIMIT,
            evidence_text=PDF_LIMIT,
            document_id=selected.id,
        )

        document_ids = {
            item.document_id
            for item in response.evidence
        }

        self.assertEqual(document_ids, {selected.id})

        self.assertNotIn(other.id, document_ids)

    # T09: Multi-document retrieval

    def test_multi_document_retrieval(self):

        first, _ = self.upload(
            [PDF_LIMIT],
            filename="upload_policy.pdf",
        )

        second, _ = self.upload(
            [AUTH_POLICY],
            filename="authentication.pdf",
        )

        response = self.evaluate(
            claim=PDF_LIMIT,
            evidence_text=PDF_LIMIT,
            query=(
                "What are the PDF upload size "
                "and authentication requirements?"
            ),
        )

        self.assertEqual(
            {
                item.document_id
                for item in response.evidence
            },
            {first.id, second.id},
        )

    # T10: Empty knowledge base

    def test_no_documents_abstention(self):

        with patch(
            f"{SERVICE}.generate_structured_answer"
        ) as generator, patch(
            f"{SERVICE}.get_nli_provider"
        ) as nli_provider:

            response = answer_question(
                db=self.db,
                query=QUESTION,
                user_id=1,
            )

            generator.assert_not_called()

            nli_provider.assert_not_called()

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(len(response.evidence), 0)

        self.assertEqual(response.answer.total_claims, 0)

        self.assertEqual(response.timings.generation_ms, 0)

        self.assertEqual(response.timings.verification_ms, 0)


if __name__ == "__main__":

    unittest.main(verbosity=2)

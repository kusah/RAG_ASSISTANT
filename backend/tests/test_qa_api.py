import unittest

from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from fastapi.testclient import TestClient
from jose import jwt

from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.main import app

from app.database.database import (
    Base,
    get_db,
)

from app.models.user import User
from app.models.document import Document

from app.auth.jwt_handler import create_access_token

from app.schemas.answer import GeneratedAnswer
from app.schemas.conflict import ConflictAnalysis

from app.schemas.verified_qa import (
    VerifiedQAResponse,
    RetrievalStatistics,
    PipelineTimings,
)

from app.services.answer_verification_service import (
    build_verified_answer,
)

from app.services.verified_qa_service import (
    answer_question,
)

from app.services.llm_provider import (
    LLMError,
    LLMConfigurationError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMTimeoutError,
    LLMConnectionError,
    LLMResponseError,
)

from app.services.extractive_answer_service import (
    ExtractiveAnswerError,
)

from app.services.nli_provider import (
    NLIProviderError,
)


MODULE = "app.api.qa"

ENDPOINT = "/qa/ask"

TEST_SECRET = "veritasrag-isolated-qa-test-secret"

TEST_ALGORITHM = "HS256"


class TestQAAPI(unittest.TestCase):

    def setUp(self):

        # Isolated SQLite database.

        self.engine = create_engine(
            "sqlite://",
            connect_args={
                "check_same_thread": False,
            },
            poolclass=StaticPool,
        )

        self.addCleanup(
            self.engine.dispose
        )

        @event.listens_for(self.engine, "connect")
        def enable_foreign_keys(connection, record):

            cursor = connection.cursor()

            try:
                cursor.execute("PRAGMA foreign_keys=ON")

            finally:
                cursor.close()

        Base.metadata.create_all(
            self.engine
        )

        self.SessionLocal = sessionmaker(
            bind=self.engine,
            autoflush=False,
            autocommit=False,
        )

        with self.SessionLocal() as db:

            first_user = User(
                username="qa_user_one",
                email="qa_one@example.com",
                hashed_password="test-placeholder",
            )

            second_user = User(
                username="qa_user_two",
                email="qa_two@example.com",
                hashed_password="test-placeholder",
            )

            db.add_all([
                first_user,
                second_user,
            ])

            db.flush()

            self.user_id = first_user.id
            self.other_user_id = second_user.id

            other_document = Document(
                filename="private.pdf",
                filepath=f"{uuid4().hex}.pdf",
                sha256_hash="a" * 64,
                file_size=100,
                mime_type="application/pdf",
                processing_status="completed",
                page_count=1,
                chunk_count=1,
                user_id=self.other_user_id,
            )

            pending_document = Document(
                filename="pending.pdf",
                filepath=f"{uuid4().hex}.pdf",
                sha256_hash="b" * 64,
                file_size=100,
                mime_type="application/pdf",
                processing_status="pending",
                page_count=0,
                chunk_count=0,
                user_id=self.user_id,
            )

            db.add_all([
                other_document,
                pending_document,
            ])

            db.flush()

            self.other_document_id = other_document.id
            self.pending_document_id = pending_document.id

            db.commit()

        # Preserve existing dependency configuration.

        original_overrides = (
            app.dependency_overrides.copy()
        )

        def restore_overrides():

            app.dependency_overrides.clear()

            app.dependency_overrides.update(
                original_overrides
            )

        self.addCleanup(
            restore_overrides
        )

        def override_get_db():

            with self.SessionLocal() as db:
                yield db

        app.dependency_overrides[get_db] = (
            override_get_db
        )

        # Use real JWT implementation with a test-only secret.

        self.enterContext(
            patch(
                "app.auth.jwt_handler.settings",
                SimpleNamespace(
                    SECRET_KEY=TEST_SECRET,
                    ALGORITHM=TEST_ALGORITHM,
                    ACCESS_TOKEN_EXPIRE_MINUTES=30,
                ),
            )
        )

        self.token = create_access_token(
            {"sub": "qa_one@example.com"}
        )

        self.other_token = create_access_token(
            {"sub": "qa_two@example.com"}
        )

        self.pipeline = self.enterContext(
            patch(
                f"{MODULE}.answer_question",
                side_effect=self.make_response,
            )
        )

        self.client = self.enterContext(
            TestClient(app)
        )

    @staticmethod
    def make_response(**kwargs):

        generated = GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

        verified = build_verified_answer(
            answer=generated,
            verifications=(),
        )

        conflict = ConflictAnalysis(
            status=(
                "not_applicable"
                if kwargs["enable_conflict_analysis"]
                else "not_run"
            ),
        )

        return VerifiedQAResponse(
            question=kwargs["query"],
            answer_mode=kwargs["answer_mode"],
            answer=verified,
            evidence=(),
            retrieval=RetrievalStatistics(
                retrieved_candidates=0,
                selected_evidence=0,
                omitted_chunks=0,
                total_characters=0,
            ),
            timings=PipelineTimings(
                retrieval_ms=0.0,
                context_ms=0.0,
                generation_ms=0.0,
                verification_ms=0.0,
                filtering_ms=0.0,
                conflict_analysis_ms=0.0,
                total_ms=0.0,
            ),
            conflict_analysis=conflict,
        )

    def post(self, token=None, **overrides):

        payload = {
            "query": "What is normalization?"
        }

        payload.update(overrides)

        selected_token = (
            self.token
            if token is None
            else token
        )

        return self.client.post(
            ENDPOINT,
            json=payload,
            headers={
                "Authorization": (
                    f"Bearer {selected_token}"
                )
            },
        )

    # Authentication tests

    def test_missing_token(self):

        response = self.client.post(
            ENDPOINT,
            json={"query": "Test question"},
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    def test_malformed_token(self):

        response = self.post(
            token="invalid-token"
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    def test_tampered_token(self):

        prefix, signature = self.token.rsplit(
            ".", 1
        )

        replacement = (
            "A" if signature[0] != "A" else "B"
        )

        tampered = (
            prefix
            + "."
            + replacement
            + signature[1:]
        )

        response = self.post(
            token=tampered
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    def test_expired_token(self):

        expired = jwt.encode(
            {
                "sub": "qa_one@example.com",
                "exp": (
                    datetime.now(timezone.utc)
                    - timedelta(minutes=1)
                ),
            },
            TEST_SECRET,
            algorithm=TEST_ALGORITHM,
        )

        response = self.post(
            token=expired
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    def test_token_without_subject(self):

        token = create_access_token({})

        response = self.post(
            token=token
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    def test_unknown_user(self):

        token = create_access_token(
            {"sub": "unknown@example.com"}
        )

        response = self.post(
            token=token
        )

        self.assertEqual(
            response.status_code, 401
        )

        self.pipeline.assert_not_called()

    # Request and forwarding tests

    def test_valid_default_request(self):

        response = self.post(
            query="  What is normalization?  "
        )

        self.assertEqual(
            response.status_code, 200
        )

        body = response.json()

        self.assertEqual(
            body["question"],
            "What is normalization?",
        )

        self.assertEqual(
            body["answer_mode"],
            "generative",
        )

        self.assertEqual(
            body["answer"]["status"],
            "insufficient_evidence",
        )

        self.pipeline.assert_called_once()

        arguments = (
            self.pipeline.call_args.kwargs
        )

        self.assertEqual(
            arguments["user_id"],
            self.user_id,
        )

        self.assertIsNone(
            arguments["document_id"]
        )

        self.assertEqual(arguments["top_k"], 5)
        self.assertEqual(arguments["candidate_k"], 20)
        self.assertEqual(arguments["rerank_k"], 10)

        self.assertFalse(
            arguments["enable_conflict_analysis"]
        )

    def test_custom_extractive_request(self):

        response = self.post(
            document_id=10,
            top_k=3,
            candidate_k=15,
            rerank_k=8,
            context_aware=True,
            answer_mode="extractive",
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.status_code, 200
        )

        arguments = (
            self.pipeline.call_args.kwargs
        )

        self.assertEqual(
            arguments["document_id"], 10
        )

        self.assertEqual(arguments["top_k"], 3)
        self.assertEqual(arguments["candidate_k"], 15)
        self.assertEqual(arguments["rerank_k"], 8)

        self.assertTrue(
            arguments["context_aware"]
        )

        self.assertTrue(
            arguments["enable_conflict_analysis"]
        )

        self.assertEqual(
            response.json()["answer_mode"],
            "extractive",
        )

        self.assertEqual(
            arguments["answer_mode"],
            "extractive",
        )

    def test_second_user_identity(self):

        response = self.post(
            token=self.other_token
        )

        self.assertEqual(
            response.status_code, 200
        )

        self.assertEqual(
            self.pipeline.call_args.kwargs["user_id"],
            self.other_user_id,
        )

    def test_invalid_request_parameters(self):

        invalid_cases = (
            {"query": ""},
            {"query": "   "},
            {"query": "x" * 4001},
            {"query": 123},
            {"document_id": 0},
            {"document_id": True},
            {"top_k": 0},
            {"top_k": "5"},
            {"top_k": True},
            {"candidate_k": 101},
            {"top_k": 15},
            {"answer_mode": "unknown"},
            {"context_aware": "true"},
            {"enable_conflict_analysis": 1},
            {"user_id": 999},
            {"unexpected": "value"},
        )

        for overrides in invalid_cases:

            with self.subTest(
                overrides=overrides
            ):

                response = self.post(
                    **overrides
                )

                self.assertEqual(
                    response.status_code,
                    422,
                )

        self.pipeline.assert_not_called()

    def test_missing_query(self):

        response = self.client.post(
            ENDPOINT,
            json={},
            headers={
                "Authorization": (
                    f"Bearer {self.token}"
                ),
            },
        )

        self.assertEqual(
            response.status_code, 422
        )

        self.pipeline.assert_not_called()

    def test_malformed_json(self):

        response = self.client.post(
            ENDPOINT,
            content="{",
            headers={
                "Authorization": (
                    f"Bearer {self.token}"
                ),
                "Content-Type": "application/json",
            },
        )

        self.assertEqual(
            response.status_code, 422
        )

        self.pipeline.assert_not_called()

    # Real document authorization tests

    def test_cross_user_document_access(self):

        self.pipeline.side_effect = (
            answer_question
        )

        response = self.post(
            document_id=self.other_document_id
        )

        self.assertEqual(
            response.status_code, 404
        )

        self.assertEqual(
            response.json(),
            {"detail": "Document is unavailable."},
        )

    def test_pending_document_access(self):

        self.pipeline.side_effect = (
            answer_question
        )

        response = self.post(
            document_id=self.pending_document_id
        )

        self.assertEqual(
            response.status_code, 404
        )

        self.assertEqual(
            response.json(),
            {"detail": "Document is unavailable."},
        )

    def test_nonexistent_document_access(self):

        self.pipeline.side_effect = (
            answer_question
        )

        response = self.post(
            document_id=999999
        )

        self.assertEqual(
            response.status_code, 404
        )

        self.assertEqual(
            response.json(),
            {"detail": "Document is unavailable."},
        )

    # Provider failure and error sanitization tests

    def test_llm_error_mapping(self):

        cases = (
            (LLMConfigurationError, 503),
            (LLMAuthenticationError, 503),
            (LLMRateLimitError, 503),
            (LLMConnectionError, 503),
            (LLMTimeoutError, 504),
            (LLMResponseError, 502),
            (LLMError, 502),
        )

        for error_type, expected in cases:

            with self.subTest(
                error_type=error_type.__name__
            ):

                self.pipeline.side_effect = (
                    error_type(
                        "Sensitive internal details"
                    )
                )

                response = self.post()

                self.assertEqual(
                    response.status_code,
                    expected,
                )

                self.assertNotIn(
                    "Sensitive internal details",
                    response.text,
                )

    def test_local_inference_error_mapping(self):

        for error_type in (
            ExtractiveAnswerError,
            NLIProviderError,
        ):

            with self.subTest(
                error_type=error_type.__name__
            ):

                self.pipeline.side_effect = (
                    error_type(
                        "Private inference failure"
                    )
                )

                response = self.post(
                    answer_mode="extractive"
                )

                self.assertEqual(
                    response.status_code, 503
                )

                self.assertNotIn(
                    "Private inference failure",
                    response.text,
                )

    def test_unexpected_error_sanitization(self):

        for error in (
            RuntimeError,
            ValueError,
        ):

            with self.subTest(
                error=error.__name__
            ):

                self.pipeline.side_effect = (
                    error(
                        "Sensitive internal exception"
                    )
                )

                response = self.post()

                self.assertEqual(
                    response.status_code, 500
                )

                self.assertEqual(
                    response.json(),
                    {
                        "detail": (
                            "Question processing failed."
                        )
                    },
                )

    def test_openapi_contract(self):

        schema = self.client.get(
            "/openapi.json"
        ).json()

        endpoint = schema["paths"][
            ENDPOINT
        ]["post"]

        self.assertIn(
            "security", endpoint
        )

        self.assertIn(
            "200", endpoint["responses"]
        )

        properties = schema["components"]["schemas"][
            "VerifiedQARequest"
        ]["properties"]

        self.assertNotIn(
            "user_id", properties
        )

        self.assertIn(
            "answer_mode", properties
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
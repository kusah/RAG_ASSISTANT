import json
import unittest

from dataclasses import replace
from unittest.mock import patch

from app.schemas.answer import GeneratedAnswer

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.answer_generation_service import (
    generate_structured_answer,
)

from app.services.citation_validation_service import (
    validate_citations,
    CitationValidationError,
)

from app.services.llm_provider import (
    LLMResponseError,
    LLMTimeoutError,
    LLMAuthenticationError,
    LLMRateLimitError,
    LLMConnectionError,
)


class TestAnswerGenerationService(unittest.TestCase):

    def setUp(self):

        text = "VeritasRAG uses FastAPI as its backend."

        self.item = EvidenceItem(
            evidence_id="E1",
            chunk_id="test_chunk_0",
            document_id=1,
            document_name="architecture.pdf",
            page_number=2,
            chunk_index=0,
            text=text,
            reranker_score=8.5,
        )

        self.context = EvidenceContext(
            items=(self.item,),
            total_characters=len(text),
            omitted_chunks=0,
        )

        self.empty_context = EvidenceContext(
            items=(),
            total_characters=0,
            omitted_chunks=0,
        )

        self.query = "Which backend framework is used?"

        self.valid_response = {
            "status": "answered",
            "claims": [
                {
                    "claim": "VeritasRAG uses FastAPI.",
                    "evidence_ids": ["E1"],
                }
            ],
        }

        patcher = patch(
            "app.services.answer_generation_service."
            "get_llm_provider"
        )

        self.provider = patcher.start()

        self.addCleanup(patcher.stop)

        self.generate = (
            self.provider.return_value.generate
        )

        self.generate.return_value = json.dumps(
            self.valid_response
        )

    def answer(self, **overrides):

        arguments = {
            "query": self.query,
            "context": self.context,
        }

        arguments.update(overrides)

        return generate_structured_answer(
            **arguments
        )

    def set_response(self, response):

        self.generate.return_value = json.dumps(
            response
        )

    # Successful generation

    def test_valid_answer(self):

        answer = self.answer()

        self.assertEqual(answer.status, "answered")
        self.assertEqual(len(answer.claims), 1)
        self.assertEqual(
            answer.claims[0].evidence_ids,
            ["E1"],
        )

    def test_provider_called_once(self):

        self.answer()

        self.provider.assert_called_once()
        self.generate.assert_called_once()

    def test_query_whitespace_removed(self):

        self.answer(query="  Backend framework?  ")

        prompt = json.loads(
            self.generate.call_args.kwargs["user_prompt"]
        )

        self.assertEqual(
            prompt["question"],
            "Backend framework?",
        )

    def test_minimal_evidence_payload(self):

        self.answer()

        prompt = json.loads(
            self.generate.call_args.kwargs["user_prompt"]
        )

        self.assertEqual(
            prompt["evidence"],
            [
                {
                    "evidence_id": "E1",
                    "text": self.item.text,
                }
            ],
        )

    def test_empty_context_abstention(self):

        answer = self.answer(
            context=self.empty_context
        )

        self.assertEqual(
            answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(answer.claims, [])

        self.provider.assert_not_called()

    def test_model_abstention(self):

        self.set_response({
            "status": "insufficient_evidence",
            "claims": [],
        })

        answer = self.answer()

        self.assertEqual(
            answer.status,
            "insufficient_evidence",
        )

    def test_multiple_claims(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "FastAPI is used.",
                    "evidence_ids": ["E1"],
                },
                {
                    "claim": "FastAPI is the backend.",
                    "evidence_ids": ["E1"],
                },
            ],
        })

        answer = self.answer()

        self.assertEqual(len(answer.claims), 2)

    def test_conflicting_evidence(self):

        second = replace(
            self.item,
            evidence_id="E2",
            chunk_id="test_chunk_1",
            chunk_index=1,
            text="VeritasRAG uses Flask as its backend.",
        )

        context = EvidenceContext(
            items=(self.item, second),
            total_characters=(
                len(self.item.text) + len(second.text)
            ),
            omitted_chunks=0,
        )

        self.set_response({
            "status": "conflicting_evidence",
            "claims": [
                {
                    "claim": "One source states FastAPI.",
                    "evidence_ids": ["E1"],
                },
                {
                    "claim": "Another source states Flask.",
                    "evidence_ids": ["E2"],
                },
            ],
        })

        answer = self.answer(context=context)

        self.assertEqual(
            answer.status,
            "conflicting_evidence",
        )

        self.assertEqual(len(answer.claims), 2)

    # Invalid inputs

    def test_invalid_query_type(self):

        for query in [None, 123, [], {}]:

            with self.subTest(query=query):

                with self.assertRaises(TypeError):

                    self.answer(query=query)

        self.provider.assert_not_called()

    def test_empty_query(self):

        for query in ["", " ", "\n\t"]:

            with self.subTest(query=query):

                with self.assertRaises(ValueError):

                    self.answer(query=query)

        self.provider.assert_not_called()

    def test_query_too_long(self):

        with self.assertRaises(ValueError):

            self.answer(query="x" * 4001)

        self.provider.assert_not_called()

    def test_invalid_context_type(self):

        with self.assertRaises(TypeError):

            self.answer(context={})

        self.provider.assert_not_called()

    # Invalid model responses

    def test_malformed_json(self):

        self.generate.return_value = "{invalid json"

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_plain_text_response(self):

        self.generate.return_value = (
            "VeritasRAG uses FastAPI."
        )

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_markdown_wrapped_json(self):

        self.generate.return_value = (
            "```json\n"
            + json.dumps(self.valid_response)
            + "\n```"
        )

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_empty_response(self):

        self.generate.return_value = ""

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_invalid_response_type(self):

        for response in [None, 123, [], {}]:

            with self.subTest(response=response):

                self.generate.return_value = response

                with self.assertRaises(LLMResponseError):

                    self.answer()

    def test_oversized_response(self):

        self.generate.return_value = "x" * 100001

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_invalid_status(self):

        self.set_response({
            "status": "unknown",
            "claims": [],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_unexpected_fields(self):

        self.set_response({
            **self.valid_response,
            "extra_answer": "Unverified information",
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_answer_without_claims(self):

        self.set_response({
            "status": "answered",
            "claims": [],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_abstention_with_claims(self):

        self.set_response({
            "status": "insufficient_evidence",
            "claims": self.valid_response["claims"],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_claim_without_citations(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "FastAPI is used.",
                    "evidence_ids": [],
                }
            ],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_blank_claim(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "   ",
                    "evidence_ids": ["E1"],
                }
            ],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    # Citation security

    def test_fabricated_citation(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "FastAPI is used.",
                    "evidence_ids": ["E999"],
                }
            ],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_mixed_valid_and_fabricated_citations(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "FastAPI is used.",
                    "evidence_ids": ["E1", "E999"],
                }
            ],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_duplicate_citations(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "FastAPI is used.",
                    "evidence_ids": ["E1", "E1"],
                }
            ],
        })

        with self.assertRaises(LLMResponseError):

            self.answer()

    def test_invalid_citation_format(self):

        for evidence_id in [
            "INVALID", "E0", "E01", "e1", "E-1"
        ]:

            with self.subTest(evidence_id=evidence_id):

                self.set_response({
                    "status": "answered",
                    "claims": [
                        {
                            "claim": "FastAPI is used.",
                            "evidence_ids": [evidence_id],
                        }
                    ],
                })

                with self.assertRaises(LLMResponseError):

                    self.answer()

    def test_duplicate_context_evidence_ids(self):

        context = EvidenceContext(
            items=(self.item, self.item),
            total_characters=len(self.item.text) * 2,
            omitted_chunks=0,
        )

        with self.assertRaises(LLMResponseError):

            self.answer(context=context)

    def test_citation_resolution(self):

        answer = self.answer()

        citations = validate_citations(
            answer=answer,
            context=self.context,
        )

        self.assertEqual(
            citations["E1"],
            self.item,
        )

        self.assertEqual(
            citations["E1"].page_number,
            2,
        )

        self.assertEqual(
            citations["E1"].document_name,
            "architecture.pdf",
        )

    def test_direct_unknown_citation_rejection(self):

        answer = GeneratedAnswer.model_validate({
            "status": "answered",
            "claims": [
                {
                    "claim": "Unsupported citation.",
                    "evidence_ids": ["E999"],
                }
            ],
        })

        with self.assertRaises(CitationValidationError):

            validate_citations(
                answer=answer,
                context=self.context,
            )

    # Provider failures

    def test_provider_timeout(self):

        self.generate.side_effect = LLMTimeoutError(
            "Request timed out."
        )

        with self.assertRaises(LLMTimeoutError):

            self.answer()

    def test_provider_authentication_failure(self):

        self.generate.side_effect = (
            LLMAuthenticationError("Authentication failed.")
        )

        with self.assertRaises(LLMAuthenticationError):

            self.answer()

    def test_provider_rate_limit(self):

        self.generate.side_effect = LLMRateLimitError(
            "Quota exceeded."
        )

        with self.assertRaises(LLMRateLimitError):

            self.answer()

    def test_provider_connection_failure(self):

        self.generate.side_effect = LLMConnectionError(
            "Connection failed."
        )

        with self.assertRaises(LLMConnectionError):

            self.answer()

    # Document the semantic verification gap

    def test_valid_citation_does_not_prove_claim(self):

        self.set_response({
            "status": "answered",
            "claims": [
                {
                    "claim": "VeritasRAG uses Django.",
                    "evidence_ids": ["E1"],
                }
            ],
        })

        answer = self.answer()

        self.assertEqual(
            answer.claims[0].claim,
            "VeritasRAG uses Django.",
        )

        # This intentionally documents a current limitation.
        # Citation existence is not semantic verification.


if __name__ == "__main__":

    unittest.main(verbosity=2)

import unittest

from unittest.mock import Mock, patch

import torch

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.nli_provider import (
    get_nli_provider,
    NLIInputError,
)

from app.services.verified_qa_service import (
    answer_question,
)

MODULE = "app.services.verified_qa_service"

class TestVerifiedQAIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Preserve the original PyTorch configuration.

        previous_threads = torch.get_num_threads()

        cls.addClassCleanup(
            torch.set_num_threads,
            previous_threads,
        )

        torch.set_num_threads(2)

        # Load and warm up the real NLI model.

        provider = get_nli_provider()

        prediction = provider.predict(
            premise=(
                "The maximum PDF upload size is 25 MB."
            ),
            hypothesis=(
                "The maximum PDF upload size is 25 MB."
            ),
        )

        print("\nREAL NLI MODEL WARMUP")

        print(
            f"Entailment: "
            f"{prediction.entailment:.6f}"
        )

    def setUp(self):

        self.db = Mock()

        self.text = (
            "The maximum PDF upload size is 25 MB."
        )

        self.query = (
            "What is the maximum PDF upload size?"
        )

    # =========================================
    # Fixture helpers
    # =========================================

    def make_context(self, *texts):

        items = tuple(
            EvidenceItem(
                evidence_id=f"E{index}",
                chunk_id=f"integration_chunk_{index}",
                document_id=index,
                document_name=f"document_{index}.pdf",
                page_number=1,
                chunk_index=0,
                text=text,
                reranker_score=0.95,
            )
            for index, text in enumerate(
                texts,
                start=1,
            )
        )

        return EvidenceContext(
            items=items,
            total_characters=sum(
                len(item.text)
                for item in items
            ),
            omitted_chunks=0,
        )

    def make_claim(
        self,
        text,
        evidence_ids=None,
    ):

        return AnswerClaim(
            claim=text,
            evidence_ids=(
                ["E1"]
                if evidence_ids is None
                else evidence_ids
            ),
        )

    def make_answer(
        self,
        *claims,
        status="answered",
    ):

        return GeneratedAnswer(
            status=status,
            claims=list(claims),
        )

    def evaluate(
        self,
        context,
        generated_answer,
    ):

        with (
            patch(
                MODULE + ".search_reranked_chunks",
                return_value=[
                    Mock()
                    for _ in context.items
                ],
            ),

            patch(
                MODULE + ".build_evidence_context",
                return_value=context,
            ),

            patch(
                MODULE + ".generate_structured_answer",
                return_value=generated_answer,
            ),
        ):

            response = answer_question(
                db=self.db,
                query=self.query,
                user_id=1,
            )

        print(
            f"\nTEST: {self._testMethodName}"
        )

        print(
            f"Answer status: "
            f"{response.answer.status}"
        )

        print(
            f"Supported: {response.supported_count}"
        )

        print(
            f"Rejected: {response.rejected_count}"
        )

        print(
            f"Conflicting: {response.conflicting_count}"
        )

        print(
            f"Support ratio: "
            f"{response.support_ratio:.4f}"
        )

        all_claims = (
            response.answer.supported_claims
            + response.answer.rejected_claims
            + response.answer.conflicting_claims
        )

        for claim in all_claims:

            print(f"Claim: {claim.claim}")

            print(f"Status: {claim.status}")

            for result in claim.evidence_results:

                prediction = result.prediction

                print(
                    f"  {result.evidence_id}: "
                    f"entailment="
                    f"{prediction.entailment:.6f}, "
                    f"contradiction="
                    f"{prediction.contradiction:.6f}, "
                    f"neutral="
                    f"{prediction.neutral:.6f}"
                )

        print(
            f"NLI latency: "
            f"{response.timings.verification_ms:.2f} ms"
        )

        print(
            f"Pipeline latency: "
            f"{response.timings.total_ms:.2f} ms"
        )

        return response

    # =========================================
    # Real NLI integration tests
    # =========================================

    def test_01_identical_claim(self):

        response = self.evaluate(
            context=self.make_context(
                self.text
            ),
            generated_answer=self.make_answer(
                self.make_claim(self.text)
            ),
        )

        self.assertEqual(
            response.answer.status,
            "verified",
        )

        self.assertEqual(
            response.support_ratio,
            1.0,
        )

    def test_02_paraphrased_claim(self):

        response = self.evaluate(
            context=self.make_context(
                self.text
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    "PDF uploads are limited to 25 MB."
                )
            ),
        )

        self.assertEqual(
            response.answer.status,
            "verified",
        )

    def test_03_numeric_contradiction(self):

        response = self.evaluate(
            context=self.make_context(
                self.text
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    "The maximum PDF upload size is 50 MB."
                )
            ),
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "contradicted",
        )

    def test_04_unsupported_claim(self):

        response = self.evaluate(
            context=self.make_context(
                "The system requires user authentication."
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    "The system supports Excel uploads."
                )
            ),
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "unsupported",
        )

    def test_05_negation_contradiction(self):

        response = self.evaluate(
            context=self.make_context(
                "The database is encrypted."
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    "The database is not encrypted."
                )
            ),
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "contradicted",
        )

    def test_06_partial_verification(self):

        response = self.evaluate(
            context=self.make_context(
                self.text,
                "The system requires user authentication.",
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    self.text,
                    ["E1"],
                ),
                self.make_claim(
                    "The system supports Excel uploads.",
                    ["E2"],
                ),
            ),
        )

        self.assertEqual(
            response.answer.status,
            "partially_verified",
        )

        self.assertEqual(
            response.supported_count,
            1,
        )

        self.assertEqual(
            response.rejected_count,
            1,
        )

        self.assertEqual(
            response.support_ratio,
            0.5,
        )

    def test_07_conflicting_documents(self):

        response = self.evaluate(
            context=self.make_context(
                self.text,
                "The maximum PDF upload size is 50 MB.",
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    self.text,
                    ["E1", "E2"],
                )
            ),
        )

        self.assertEqual(
            response.answer.status,
            "conflicting_evidence",
        )

        self.assertEqual(
            response.conflicting_count,
            1,
        )

        self.assertEqual(
            response.supported_count,
            0,
        )

    def test_08_generation_conflict_preserved(self):

        second_text = (
            "The maximum PDF upload size is 50 MB."
        )

        response = self.evaluate(
            context=self.make_context(
                self.text,
                second_text,
            ),
            generated_answer=self.make_answer(
                self.make_claim(
                    self.text,
                    ["E1"],
                ),
                self.make_claim(
                    second_text,
                    ["E2"],
                ),
                status="conflicting_evidence",
            ),
        )

        self.assertEqual(
            response.answer.status,
            "conflicting_evidence",
        )

        self.assertTrue(
            response.answer.source_conflict
        )

        self.assertEqual(
            response.supported_count,
            2,
        )

    def test_09_empty_retrieval(self):

        with (
            patch(
                MODULE + ".search_reranked_chunks",
                return_value=[],
            ),

            patch(
                MODULE + ".build_evidence_context",
                return_value=self.make_context(),
            ),

            patch(
                MODULE + ".generate_structured_answer"
            ) as generation,

            patch(
                MODULE + ".get_nli_provider",
                wraps=get_nli_provider,
            ) as nli,
        ):

            response = answer_question(
                db=self.db,
                query=self.query,
                user_id=1,
            )

            self.assertEqual(
                response.answer.status,
                "insufficient_evidence",
            )

            generation.assert_not_called()

            nli.assert_not_called()

            self.assertEqual(
                response.timings.verification_ms,
                0.0,
            )

    def test_10_generation_abstention(self):

        with patch(
            MODULE + ".get_nli_provider",
            wraps=get_nli_provider,
        ) as nli:

            response = self.evaluate(
                context=self.make_context(
                    self.text
                ),
                generated_answer=self.make_answer(
                    status="insufficient_evidence"
                ),
            )

            self.assertEqual(
                response.answer.total_claims,
                0,
            )

            self.assertEqual(
                response.timings.verification_ms,
                0.0,
            )

            nli.assert_not_called()

    def test_11_fabricated_citation(self):

        with self.assertRaises(ValueError):

            self.evaluate(
                context=self.make_context(
                    self.text
                ),
                generated_answer=self.make_answer(
                    self.make_claim(
                        self.text,
                        ["E99"],
                    )
                ),
            )

    def test_12_oversized_nli_input(self):

        oversized_text = (
            "authentication " * 600
        )

        with patch(
            MODULE + ".build_verified_answer"
        ) as filtering:

            with self.assertRaises(NLIInputError):

                self.evaluate(
                    context=self.make_context(
                        oversized_text
                    ),
                    generated_answer=self.make_answer(
                        self.make_claim(
                            "Authentication is required."
                        )
                    ),
                )

            filtering.assert_not_called()

if __name__ == "__main__":

    unittest.main()
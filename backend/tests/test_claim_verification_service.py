
import unittest
from unittest.mock import Mock, call

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.schemas.verification import (
    NLIPrediction,
    ClaimVerification,
)

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.claim_verification_service import (
    verify_claims,
)


class TestClaimVerificationService(unittest.TestCase):

    def setUp(self):

        self.e1 = EvidenceItem(
            evidence_id="E1",
            chunk_id="chunk_1",
            document_id=1,
            document_name="policy.pdf",
            page_number=1,
            chunk_index=0,
            text="The maximum PDF upload size is 25 MB.",
            reranker_score=0.95,
        )

        self.e2 = EvidenceItem(
            evidence_id="E2",
            chunk_id="chunk_2",
            document_id=2,
            document_name="updated_policy.pdf",
            page_number=2,
            chunk_index=0,
            text="The maximum PDF upload size is 50 MB.",
            reranker_score=0.90,
        )

        self.e3 = EvidenceItem(
            evidence_id="E3",
            chunk_id="chunk_3",
            document_id=1,
            document_name="policy.pdf",
            page_number=3,
            chunk_index=1,
            text="Users must authenticate before uploading files.",
            reranker_score=0.85,
        )

        items = (self.e1, self.e2, self.e3)

        self.context = EvidenceContext(
            items=items,
            total_characters=sum(
                len(item.text) for item in items
            ),
            omitted_chunks=0,
        )

        self.claim = (
            "The maximum PDF upload size is 25 MB."
        )

        self.provider = Mock()

        self.support = NLIPrediction(
            entailment=0.95,
            contradiction=0.02,
            neutral=0.03,
        )

        self.contradiction = NLIPrediction(
            entailment=0.02,
            contradiction=0.96,
            neutral=0.02,
        )

        self.neutral = NLIPrediction(
            entailment=0.05,
            contradiction=0.05,
            neutral=0.90,
        )

    def make_answer(self, evidence_ids=None):

        if evidence_ids is None:
            evidence_ids = ["E1"]

        return GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    claim=self.claim,
                    evidence_ids=evidence_ids,
                )
            ],
        )

    # 1. Supported claim

    def test_supported_claim(self):

        self.provider.predict.return_value = self.support

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].status, "supported")
        self.assertIsInstance(result[0], ClaimVerification)

    # 2. Contradicted claim

    def test_contradicted_claim(self):

        self.provider.predict.return_value = (
            self.contradiction
        )

        result = verify_claims(
            self.make_answer(["E2"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "contradicted")

    # 3. Unsupported claim

    def test_unsupported_claim(self):

        self.provider.predict.return_value = self.neutral

        result = verify_claims(
            self.make_answer(["E3"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 4. Conflicting evidence

    def test_conflicting_evidence(self):

        self.provider.predict.side_effect = [
            self.support,
            self.contradiction,
        ]

        result = verify_claims(
            self.make_answer(["E1", "E2"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "conflicting")

    # 5. Support and neutral evidence

    def test_support_with_neutral(self):

        self.provider.predict.side_effect = [
            self.support,
            self.neutral,
        ]

        result = verify_claims(
            self.make_answer(["E1", "E3"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "supported")

    # 6. Contradiction and neutral evidence

    def test_contradiction_with_neutral(self):

        self.provider.predict.side_effect = [
            self.contradiction,
            self.neutral,
        ]

        result = verify_claims(
            self.make_answer(["E2", "E3"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "contradicted")

    # 7. All evidence is neutral

    def test_all_neutral(self):

        self.provider.predict.return_value = self.neutral

        result = verify_claims(
            self.make_answer(["E1", "E2", "E3"]),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 8. Exact entailment threshold

    def test_exact_entailment_threshold(self):

        self.provider.predict.return_value = NLIPrediction(
            entailment=0.80,
            contradiction=0.10,
            neutral=0.10,
        )

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "supported")

    # 9. Below entailment threshold

    def test_below_entailment_threshold(self):

        self.provider.predict.return_value = NLIPrediction(
            entailment=0.7999,
            contradiction=0.10,
            neutral=0.1001,
        )

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 10. Exact contradiction threshold

    def test_exact_contradiction_threshold(self):

        self.provider.predict.return_value = NLIPrediction(
            entailment=0.10,
            contradiction=0.80,
            neutral=0.10,
        )

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "contradicted")

    # 11. Below contradiction threshold

    def test_below_contradiction_threshold(self):

        self.provider.predict.return_value = NLIPrediction(
            entailment=0.10,
            contradiction=0.7999,
            neutral=0.1001,
        )

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 12. Custom entailment threshold

    def test_custom_entailment_threshold(self):

        self.provider.predict.return_value = self.support

        result = verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
            entailment_threshold=0.98,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 13. Custom contradiction threshold

    def test_custom_contradiction_threshold(self):

        self.provider.predict.return_value = (
            self.contradiction
        )

        result = verify_claims(
            self.make_answer(["E2"]),
            self.context,
            self.provider,
            contradiction_threshold=0.98,
        )

        self.assertEqual(result[0].status, "unsupported")

    # 14. Invalid entailment thresholds

    def test_invalid_entailment_thresholds(self):

        invalid_values = [
            -0.1,
            0.0,
            0.5,
            1.1,
            True,
            "0.8",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    verify_claims(
                        self.make_answer(),
                        self.context,
                        self.provider,
                        entailment_threshold=value,
                    )

        self.provider.predict.assert_not_called()

    # 15. Invalid contradiction thresholds

    def test_invalid_contradiction_thresholds(self):

        invalid_values = [
            -1.0,
            0.5,
            1.01,
            False,
            "0.9",
            None,
            float("nan"),
            float("inf"),
            float("-inf"),
        ]

        for value in invalid_values:

            with self.subTest(value=value):

                with self.assertRaises(ValueError):

                    verify_claims(
                        self.make_answer(),
                        self.context,
                        self.provider,
                        contradiction_threshold=value,
                    )

        self.provider.predict.assert_not_called()

    # 16. Fabricated citation

    def test_fabricated_citation(self):

        with self.assertRaises(ValueError):

            verify_claims(
                self.make_answer(["E99"]),
                self.context,
                self.provider,
            )

        self.provider.predict.assert_not_called()

    # 17. Valid and fabricated citations

    def test_mixed_valid_and_invalid_citations(self):

        with self.assertRaises(ValueError):

            verify_claims(
                self.make_answer(["E1", "E99"]),
                self.context,
                self.provider,
            )

        self.provider.predict.assert_not_called()

    # 18. Abstention must not invoke NLI

    def test_abstention_skips_inference(self):

        answer = GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

        result = verify_claims(
            answer,
            self.context,
            self.provider,
        )

        self.assertEqual(result, ())
        self.provider.predict.assert_not_called()

    # 19. Invalid provider

    def test_invalid_provider(self):

        with self.assertRaises(TypeError):

            verify_claims(
                self.make_answer(),
                self.context,
                object(),
            )

    # 20. Invalid prediction type

    def test_invalid_prediction_type(self):

        self.provider.predict.return_value = {
            "entailment": 0.95,
            "contradiction": 0.02,
            "neutral": 0.03,
        }

        with self.assertRaises(TypeError):

            verify_claims(
                self.make_answer(),
                self.context,
                self.provider,
            )

    # 21. Provider inference failure

    def test_provider_failure(self):

        self.provider.predict.side_effect = RuntimeError(
            "NLI inference failed."
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "NLI inference failed",
        ):

            verify_claims(
                self.make_answer(),
                self.context,
                self.provider,
            )

    # 22. Premise and hypothesis ordering

    def test_premise_hypothesis_order(self):

        self.provider.predict.return_value = self.support

        verify_claims(
            self.make_answer(),
            self.context,
            self.provider,
        )

        self.provider.predict.assert_called_once_with(
            premise=self.e1.text,
            hypothesis=self.claim,
        )

    # 23. Evidence traceability and complete evaluation

    def test_evidence_traceability(self):

        self.provider.predict.side_effect = [
            self.support,
            self.contradiction,
            self.neutral,
        ]

        result = verify_claims(
            self.make_answer(["E1", "E2", "E3"]),
            self.context,
            self.provider,
        )

        verification = result[0]

        self.assertEqual(verification.claim, self.claim)
        self.assertEqual(verification.status, "conflicting")
        self.assertEqual(len(verification.evidence_results), 3)

        self.assertEqual(
            [
                item.evidence_id
                for item in verification.evidence_results
            ],
            ["E1", "E2", "E3"],
        )

        self.assertEqual(
            [
                item.prediction
                for item in verification.evidence_results
            ],
            [
                self.support,
                self.contradiction,
                self.neutral,
            ],
        )

        self.assertEqual(
            self.provider.predict.call_args_list,
            [
                call(
                    premise=self.e1.text,
                    hypothesis=self.claim,
                ),
                call(
                    premise=self.e2.text,
                    hypothesis=self.claim,
                ),
                call(
                    premise=self.e3.text,
                    hypothesis=self.claim,
                ),
            ],
        )

    # 24. Multiple independent claims

    def test_multiple_claims(self):

        second_claim = (
            "Users must authenticate before uploading files."
        )

        answer = GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    claim=self.claim,
                    evidence_ids=["E1"],
                ),
                AnswerClaim(
                    claim=second_claim,
                    evidence_ids=["E3"],
                ),
            ],
        )

        self.provider.predict.side_effect = [
            self.support,
            self.neutral,
        ]

        result = verify_claims(
            answer,
            self.context,
            self.provider,
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(result[0].claim, self.claim)
        self.assertEqual(result[0].status, "supported")

        self.assertEqual(result[1].claim, second_claim)
        self.assertEqual(result[1].status, "unsupported")

        self.assertEqual(
            self.provider.predict.call_count,
            2,
        )


if __name__ == "__main__":
    unittest.main()

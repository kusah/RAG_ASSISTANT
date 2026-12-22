
import unittest

from pydantic import ValidationError

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.schemas.verification import (
    NLIPrediction,
    EvidenceVerification,
    ClaimVerification,
)

from app.schemas.verified_answer import VerifiedAnswer

from app.services.answer_verification_service import (
    build_verified_answer,
    AnswerVerificationError,
)


class TestAnswerVerificationService(unittest.TestCase):

    def make_pair(
        self,
        text,
        status="supported",
        evidence_id="E1",
    ):

        probabilities = {
            "supported": (0.95, 0.02, 0.03),
            "unsupported": (0.05, 0.05, 0.90),
            "contradicted": (0.02, 0.96, 0.02),
        }

        if status == "conflicting":

            evidence_ids = ["E1", "E2"]

            evidence_results = (
                EvidenceVerification(
                    evidence_id="E1",
                    prediction=NLIPrediction(
                        entailment=0.95,
                        contradiction=0.02,
                        neutral=0.03,
                    ),
                ),
                EvidenceVerification(
                    evidence_id="E2",
                    prediction=NLIPrediction(
                        entailment=0.02,
                        contradiction=0.96,
                        neutral=0.02,
                    ),
                ),
            )

        else:

            e, c, n = probabilities[status]

            evidence_ids = [evidence_id]

            evidence_results = (
                EvidenceVerification(
                    evidence_id=evidence_id,
                    prediction=NLIPrediction(
                        entailment=e,
                        contradiction=c,
                        neutral=n,
                    ),
                ),
            )

        original = AnswerClaim(
            claim=text,
            evidence_ids=evidence_ids,
        )

        verified = ClaimVerification(
            claim=text,
            status=status,
            evidence_results=evidence_results,
        )

        return original, verified

    def setUp(self):

        self.supported = self.make_pair(
            "PDF upload limit is 25 MB.",
            "supported",
        )

        self.unsupported = self.make_pair(
            "Excel files are supported.",
            "unsupported",
        )

        self.contradicted = self.make_pair(
            "PDF upload limit is 50 MB.",
            "contradicted",
        )

        self.conflicting = self.make_pair(
            "The maximum upload size is 25 MB.",
            "conflicting",
        )

    def make_answer(self, *pairs):

        return GeneratedAnswer(
            status="answered",
            claims=[pair[0] for pair in pairs],
        )

    def evaluate(self, *pairs):

        answer = self.make_answer(*pairs)

        results = tuple(
            pair[1] for pair in pairs
        )

        return build_verified_answer(
            answer,
            results,
        )

    # ======================================
    # DECISION TABLE TESTING
    # ======================================

    # 1
    def test_single_supported_claim(self):

        result = self.evaluate(self.supported)

        self.assertEqual(result.status, "verified")
        self.assertEqual(result.supported_count, 1)

    # 2
    def test_all_claims_supported(self):

        second = self.make_pair(
            "Authentication is required."
        )

        result = self.evaluate(
            self.supported,
            second,
        )

        self.assertEqual(result.status, "verified")
        self.assertEqual(result.supported_count, 2)
        self.assertEqual(result.support_ratio, 1.0)

    # 3
    def test_supported_and_unsupported(self):

        result = self.evaluate(
            self.supported,
            self.unsupported,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.rejected_count, 1)

    # 4
    def test_supported_and_contradicted(self):

        result = self.evaluate(
            self.supported,
            self.contradicted,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.rejected_count, 1)

    # 5
    def test_supported_and_conflicting(self):

        result = self.evaluate(
            self.supported,
            self.conflicting,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.conflicting_count, 1)

    # 6
    def test_all_four_claim_categories(self):

        result = self.evaluate(
            self.supported,
            self.unsupported,
            self.contradicted,
            self.conflicting,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.rejected_count, 2)
        self.assertEqual(result.conflicting_count, 1)
        self.assertEqual(result.total_claims, 4)

    # 7
    def test_only_unsupported_claim(self):

        result = self.evaluate(self.unsupported)

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.supported_count, 0)

    # 8
    def test_only_contradicted_claim(self):

        result = self.evaluate(self.contradicted)

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

    # 9
    def test_unsupported_and_contradicted(self):

        result = self.evaluate(
            self.unsupported,
            self.contradicted,
        )

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.rejected_count, 2)

    # 10
    def test_only_conflicting_claim(self):

        result = self.evaluate(self.conflicting)

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertEqual(result.conflicting_count, 1)

    # 11
    def test_conflict_with_rejected_claims(self):

        result = self.evaluate(
            self.conflicting,
            self.unsupported,
            self.contradicted,
        )

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertEqual(result.supported_count, 0)
        self.assertEqual(result.rejected_count, 2)

    # ======================================
    # ABSTENTION AND BOUNDARY TESTING
    # ======================================

    # 12
    def test_insufficient_evidence_abstention(self):

        answer = GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

        result = build_verified_answer(answer, ())

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.total_claims, 0)

    # 13
    
    def test_generated_conflict_is_preserved(self):

        first = self.make_pair(
            "One source states FastAPI.",
            "supported",
            "E1",
        )

        second = self.make_pair(
            "Another source states Flask.",
            "supported",
            "E2",
        )

        answer = GeneratedAnswer(
            status="conflicting_evidence",
            claims=[
                first[0],
                second[0],
            ],
        )

        result = build_verified_answer(
            answer,
            (
                first[1],
                second[1],
            ),
        )

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertTrue(result.source_conflict)
        self.assertEqual(result.total_claims, 2)
        self.assertEqual(result.supported_count, 2)
        self.assertEqual(result.support_ratio, 1.0)


    # 14
    def test_empty_answer_support_ratio(self):

        result = VerifiedAnswer(
            status="insufficient_evidence",
            total_claims=0,
        )

        self.assertEqual(result.support_ratio, 0.0)

    # 15
    def test_partial_support_ratio(self):

        result = self.evaluate(
            self.supported,
            self.unsupported,
            self.contradicted,
        )

        self.assertAlmostEqual(
            result.support_ratio,
            1 / 3,
        )

    # 16
    def test_maximum_twenty_claims(self):

        pairs = [
            self.make_pair(f"Unique claim {i}.")
            for i in range(20)
        ]

        result = self.evaluate(*pairs)

        self.assertEqual(result.total_claims, 20)
        self.assertEqual(result.supported_count, 20)
        self.assertEqual(result.status, "verified")

    # ======================================
    # INPUT VALIDATION AND NEGATIVE TESTING
    # ======================================

    # 17
    def test_invalid_answer_type(self):

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(None, ())

    # 18
    def test_invalid_verification_collection(self):

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                [self.supported[1]],
            )

    # 19
    def test_invalid_verification_item(self):

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(answer, (None,))

    # 20
    def test_missing_verification(self):

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(answer, ())

    # 21
    def test_extra_verification(self):

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (
                    self.supported[1],
                    self.unsupported[1],
                ),
            )

    # 22
    def test_claim_content_mismatch(self):

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (self.unsupported[1],),
            )

    # 23
    def test_reordered_verification_results(self):

        answer = self.make_answer(
            self.supported,
            self.unsupported,
        )

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (
                    self.unsupported[1],
                    self.supported[1],
                ),
            )

    # 24
    def test_evidence_id_mismatch(self):

        wrong = self.make_pair(
            self.supported[0].claim,
            evidence_id="E99",
        )

        answer = self.make_answer(self.supported)

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (wrong[1],),
            )

    # 25
    def test_missing_evidence_reference(self):

        original = self.conflicting[0]

        verified = ClaimVerification(
            claim=original.claim,
            status="supported",
            evidence_results=(
                self.conflicting[1].evidence_results[0],
            ),
        )

        answer = GeneratedAnswer(
            status="answered",
            claims=[original],
        )

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (verified,),
            )

    # 26
    def test_reordered_evidence_references(self):

        original, verified = self.conflicting

        reordered = ClaimVerification(
            claim=verified.claim,
            status=verified.status,
            evidence_results=tuple(
                reversed(verified.evidence_results)
            ),
        )

        answer = GeneratedAnswer(
            status="answered",
            claims=[original],
        )

        with self.assertRaises(
            AnswerVerificationError
        ):

            build_verified_answer(
                answer,
                (reordered,),
            )

    # 27
    def test_duplicate_claim(self):

        with self.assertRaises(
            AnswerVerificationError
        ):

            self.evaluate(
                self.supported,
                self.supported,
            )

    # 28
    def test_case_insensitive_duplicate(self):

        duplicate = self.make_pair(
            self.supported[0].claim.upper()
        )

        with self.assertRaises(
            AnswerVerificationError
        ):

            self.evaluate(
                self.supported,
                duplicate,
            )

    # 29
    def test_whitespace_normalized_duplicate(self):

        duplicate = self.make_pair(
            "PDF  upload   limit is 25 MB."
        )

        with self.assertRaises(
            AnswerVerificationError
        ):

            self.evaluate(
                self.supported,
                duplicate,
            )

    # ======================================
    # DATA INTEGRITY TESTING
    # ======================================

    # 30
    def test_supported_claim_order_preserved(self):

        second = self.make_pair(
            "Authentication is required."
        )

        result = self.evaluate(
            self.supported,
            self.unsupported,
            second,
        )

        self.assertEqual(
            result.supported_claims,
            (
                self.supported[1],
                second[1],
            ),
        )

    # 31
    def test_evidence_traceability_preserved(self):

        result = self.evaluate(
            self.conflicting
        )

        self.assertEqual(
            result.conflicting_claims[0],
            self.conflicting[1],
        )

        self.assertEqual(
            tuple(
                evidence.evidence_id
                for evidence in
                result.conflicting_claims[0].evidence_results
            ),
            ("E1", "E2"),
        )

    # 32
    def test_original_answer_not_modified(self):

        answer = self.make_answer(
            self.supported,
            self.unsupported,
        )

        original_data = answer.model_dump()

        build_verified_answer(
            answer,
            (
                self.supported[1],
                self.unsupported[1],
            ),
        )

        self.assertEqual(
            answer.model_dump(),
            original_data,
        )

    # ======================================
    # SCHEMA VALIDATION TESTING
    # ======================================

    # 33
    def test_schema_rejects_incorrect_count(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="verified",
                supported_claims=(self.supported[1],),
                total_claims=2,
            )

    # 34
    def test_schema_rejects_empty_verified_answer(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="verified",
                total_claims=0,
            )

    # 35
    def test_schema_rejects_invalid_supported_group(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="verified",
                supported_claims=(self.unsupported[1],),
                total_claims=1,
            )

    # 36
    def test_schema_rejects_invalid_rejected_group(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="insufficient_evidence",
                rejected_claims=(self.supported[1],),
                total_claims=1,
            )

    # 37
    def test_schema_rejects_invalid_conflicting_group(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="conflicting_evidence",
                conflicting_claims=(self.supported[1],),
                total_claims=1,
            )

    # 38
    def test_schema_rejects_invalid_answer_status(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="verified",
                supported_claims=(self.supported[1],),
                rejected_claims=(self.unsupported[1],),
                total_claims=2,
            )

    # 39
    def test_schema_rejects_out_of_range_counts(self):

        for count in (-1, 21):

            with self.subTest(count=count):

                with self.assertRaises(ValidationError):

                    VerifiedAnswer(
                        status="insufficient_evidence",
                        total_claims=count,
                    )

    # 40
    def test_verified_answer_is_immutable(self):

        result = self.evaluate(self.supported)

        with self.assertRaises(ValidationError):

            result.status = "insufficient_evidence"
    
    # 41
    def test_empty_generated_conflict_rejected(self):

        with self.assertRaises(ValidationError):

            GeneratedAnswer(
                status="conflicting_evidence",
                claims=[],
            )

    # 42
    def test_generated_conflict_with_rejected_claim(self):

        answer = GeneratedAnswer(
            status="conflicting_evidence",
            claims=[
                self.supported[0],
                self.unsupported[0],
            ],
        )

        result = build_verified_answer(
            answer,
            (
                self.supported[1],
                self.unsupported[1],
            ),
        )

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertTrue(result.source_conflict)
        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.rejected_count, 1)
        self.assertEqual(result.support_ratio, 0.5)

    # 43
    def test_generated_conflict_without_supported_claims(self):

        answer = GeneratedAnswer(
            status="conflicting_evidence",
            claims=[
                self.unsupported[0],
                self.contradicted[0],
            ],
        )

        result = build_verified_answer(
            answer,
            (
                self.unsupported[1],
                self.contradicted[1],
            ),
        )

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertTrue(result.source_conflict)
        self.assertEqual(result.supported_count, 0)
        self.assertEqual(result.rejected_count, 2)
        self.assertEqual(result.support_ratio, 0.0)

    # 44
    def test_schema_rejects_verified_source_conflict(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="verified",
                source_conflict=True,
                supported_claims=(
                    self.supported[1],
                ),
                total_claims=1,
            )

    # 45
    def test_schema_rejects_empty_source_conflict(self):

        with self.assertRaises(ValidationError):

            VerifiedAnswer(
                status="conflicting_evidence",
                source_conflict=True,
                total_claims=0,
            )


if __name__ == "__main__":
    unittest.main()

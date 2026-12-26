import unittest

from pydantic import ValidationError

from app.schemas.verification import NLIPrediction

from app.schemas.conflict import (
    SourceClaim,
    ClaimPair,
    BidirectionalNLIScores,
    ConflictFinding,
    ConflictStatistics,
    ConflictAnalysis,
)


class TestConflictSchema(unittest.TestCase):

    def setUp(self):

        self.left = self.make_claim(
            1, 1, "The upload limit is 25 MB."
        )

        self.right = self.make_claim(
            2, 2, "The upload limit is 50 MB."
        )

        self.pair = ClaimPair(
            left=self.left,
            right=self.right,
        )

    def make_claim(self, number, document_id, text, **overrides):

        data = {
            "claim_id": f"C{number}",
            "evidence_id": f"E{number}",
            "document_id": document_id,
            "text": text,
            "start_char": 0,
            "end_char": len(text),
        }

        data.update(overrides)

        return SourceClaim(**data)

    def prediction(self, contradiction):

        return NLIPrediction(
            entailment=0.0,
            contradiction=contradiction,
            neutral=1.0 - contradiction,
        )

    def finding(self, forward=0.95, reverse=0.96,
                decision="conflict", **overrides):

        data = {
            "pair": self.pair,
            "scores": BidirectionalNLIScores(
                forward=self.prediction(forward),
                reverse=self.prediction(reverse),
            ),
            "decision": decision,
            "reason": "Synthetic test decision.",
        }

        data.update(overrides)

        return ConflictFinding(**data)

    def analysis(self, **overrides):

        data = {
            "status": "completed",
            "claims": (self.left, self.right),
            "findings": (self.finding(),),
            "statistics": ConflictStatistics(
                source_claims=2,
                candidate_pairs=1,
                evaluated_pairs=1,
            ),
        }

        data.update(overrides)

        return ConflictAnalysis(**data)

    def test_01_valid_source_claim(self):

        self.assertEqual(self.left.claim_id, "C1")
        self.assertEqual(self.left.start_char, 0)
        self.assertEqual(
            self.left.end_char, len(self.left.text)
        )

    def test_02_invalid_claim_id(self):

        for value in ("C0", "C01", "X1", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.make_claim(
                        1, 1, "Claim.", claim_id=value
                    )

    def test_03_invalid_evidence_id(self):

        for value in ("E0", "E01", "C1", ""):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.make_claim(
                        1, 1, "Claim.", evidence_id=value
                    )

    def test_04_invalid_document_id(self):

        for value in (0, -1, True, "1"):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.make_claim(1, value, "Claim.")

    def test_05_blank_claim(self):

        for value in ("", " ", "\n\t"):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    self.make_claim(1, 1, value)

    def test_06_claim_length_boundary(self):

        self.make_claim(1, 1, "a" * 1000)

        with self.assertRaises(ValidationError):
            self.make_claim(1, 1, "a" * 1001)

    def test_07_invalid_offsets(self):

        for overrides in (
            {"start_char": -1},
            {"start_char": 10},
            {"end_char": 0},
            {"end_char": 50001},
            {"end_char": 2},
            {"start_char": True},
        ):
            with self.subTest(overrides=overrides):
                with self.assertRaises(ValidationError):
                    self.make_claim(
                        1, 1, "Claim.", **overrides
                    )

    def test_08_immutable_claim(self):

        with self.assertRaises(ValidationError):
            self.left.text = "Modified."

    def test_09_extra_metadata_rejected(self):

        with self.assertRaises(ValidationError):
            self.make_claim(
                1, 1, "Claim.", filepath="private.pdf"
            )

    def test_10_valid_cross_document_pair(self):

        self.assertEqual(self.pair.pair_key, ("C1", "C2"))

    def test_11_same_document_rejected(self):

        with self.assertRaises(ValidationError):
            ClaimPair(
                left=self.left,
                right=self.make_claim(2, 1, "Other."),
            )

    def test_12_duplicate_claim_id_rejected(self):

        with self.assertRaises(ValidationError):
            ClaimPair(
                left=self.left,
                right=self.make_claim(1, 2, "Other."),
            )

    def test_13_same_evidence_rejected(self):

        with self.assertRaises(ValidationError):
            ClaimPair(
                left=self.left,
                right=self.make_claim(
                    2, 2, "Other.", evidence_id="E1"
                ),
            )

    def test_14_pair_key_is_symmetric(self):

        reverse = ClaimPair(
            left=self.right,
            right=self.left,
        )

        self.assertEqual(
            self.pair.pair_key, reverse.pair_key
        )

    def test_15_bidirectional_scores(self):

        scores = self.finding().scores

        self.assertEqual(scores.minimum_contradiction, 0.95)
        self.assertEqual(scores.maximum_contradiction, 0.96)

    def test_16_invalid_nli_probabilities(self):

        with self.assertRaises(ValidationError):
            NLIPrediction(
                entailment=0.8,
                contradiction=0.8,
                neutral=0.0,
            )

    def test_17_valid_conflict(self):

        result = self.finding()

        self.assertTrue(result.screening_positive)
        self.assertFalse(result.potential_conflict)

    def test_18_potential_conflict(self):

        result = self.finding(decision="uncertain")

        self.assertTrue(result.screening_positive)
        self.assertTrue(result.potential_conflict)

    def test_19_directional_disagreement(self):

        result = self.finding(
            0.95, 0.70, "uncertain"
        )

        self.assertFalse(result.screening_positive)
        self.assertFalse(result.potential_conflict)

    def test_20_low_scores(self):

        result = self.finding(
            0.30, 0.40, "no_conflict_detected"
        )

        self.assertFalse(result.screening_positive)

    def test_21_inclusive_threshold(self):

        result = self.finding(0.80, 0.80)

        self.assertTrue(result.screening_positive)

    def test_22_invalid_conflict_decisions(self):

        for forward, reverse in (
            (0.95, 0.70),
            (0.70, 0.95),
            (0.30, 0.40),
        ):
            with self.subTest(
                forward=forward, reverse=reverse
            ):
                with self.assertRaises(ValidationError):
                    self.finding(forward, reverse)

    def test_23_positive_signal_cannot_be_negative(self):

        for forward, reverse in (
            (0.95, 0.96),
            (0.95, 0.70),
            (0.70, 0.95),
        ):
            with self.subTest(
                forward=forward, reverse=reverse
            ):
                with self.assertRaises(ValidationError):
                    self.finding(
                        forward, reverse,
                        "no_conflict_detected"
                    )

    def test_24_low_scores_cannot_be_uncertain(self):

        with self.assertRaises(ValidationError):
            self.finding(0.30, 0.40, "uncertain")

    def test_25_blank_reason(self):

        with self.assertRaises(ValidationError):
            self.finding(reason="   ")

    def test_26_valid_statistics(self):

        stats = ConflictStatistics(
            source_claims=10,
            candidate_pairs=30,
            evaluated_pairs=15,
            failed_pairs=5,
            skipped_pairs=10,
        )

        self.assertEqual(stats.evaluated_pairs, 15)

    def test_27_inconsistent_counts(self):

        with self.assertRaises(ValidationError):
            ConflictStatistics(
                source_claims=2,
                candidate_pairs=1,
            )

    def test_28_impossible_pair_count(self):

        with self.assertRaises(ValidationError):
            ConflictStatistics(
                source_claims=2,
                candidate_pairs=2,
                skipped_pairs=2,
            )

    def test_29_budget_exceeded(self):

        with self.assertRaises(ValidationError):
            ConflictStatistics(
                source_claims=10,
                candidate_pairs=21,
                evaluated_pairs=20,
                failed_pairs=1,
            )

    def test_30_default_analysis(self):

        result = ConflictAnalysis()

        self.assertEqual(result.status, "not_run")
        self.assertEqual(result.findings, ())
        self.assertEqual(result.verified_conflict_count, 0)

    def test_31_completed_analysis(self):

        result = self.analysis()

        self.assertEqual(result.status, "completed")
        self.assertEqual(result.verified_conflict_count, 1)

    def test_32_partial_analysis(self):

        result = self.analysis(
            status="partial",
            statistics=ConflictStatistics(
                source_claims=2,
                omitted_claims=1,
                candidate_pairs=1,
                evaluated_pairs=1,
            ),
        )

        self.assertEqual(result.status, "partial")

    def test_33_incomplete_cannot_be_completed(self):

        with self.assertRaises(ValidationError):
            self.analysis(
                statistics=ConflictStatistics(
                    source_claims=2,
                    omitted_claims=1,
                    candidate_pairs=1,
                    evaluated_pairs=1,
                )
            )

    def test_34_unknown_claim_rejected(self):

        unknown = self.make_claim(3, 3, "Unknown.")

        finding = self.finding(
            pair=ClaimPair(
                left=self.left,
                right=unknown,
            )
        )

        with self.assertRaises(ValidationError):
            self.analysis(findings=(finding,))

    def test_35_reversed_duplicate_rejected(self):

        third = self.make_claim(3, 3, "Third claim.")

        reverse = self.finding(
            pair=ClaimPair(
                left=self.right,
                right=self.left,
            )
        )

        with self.assertRaises(ValidationError):
            self.analysis(
                claims=(self.left, self.right, third),
                findings=(self.finding(), reverse),
                statistics=ConflictStatistics(
                    source_claims=3,
                    candidate_pairs=3,
                    evaluated_pairs=2,
                    skipped_pairs=1,
                ),
            )

    def test_36_failed_analysis(self):

        result = ConflictAnalysis(
            status="failed",
            claims=(self.left, self.right),
            statistics=ConflictStatistics(
                source_claims=2,
                candidate_pairs=1,
                failed_pairs=1,
            ),
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.findings, ())

    def test_37_failed_analysis_with_findings(self):

        with self.assertRaises(ValidationError):
            self.analysis(status="failed")

    def test_38_inactive_analysis_with_results(self):

        for status in ("not_run", "not_applicable"):
            with self.subTest(status=status):
                with self.assertRaises(ValidationError):
                    self.analysis(status=status)

    def test_39_nonfinite_elapsed_time(self):

        for value in (
            float("nan"), float("inf"), float("-inf")
        ):
            with self.subTest(value=value):
                with self.assertRaises(ValidationError):
                    ConflictAnalysis(elapsed_ms=value)

    def test_40_serialized_counts(self):

        result = self.analysis(
            findings=(
                self.finding(decision="uncertain"),
            ),
        )

        data = result.model_dump()

        self.assertEqual(data["verified_conflict_count"], 0)
        self.assertEqual(data["potential_conflict_count"], 1)
        self.assertEqual(data["uncertain_count"], 1)
        self.assertEqual(data["no_conflict_detected_count"], 0)


    def test_41_exact_cross_document_inventory(self):

        third = self.make_claim(3, 1, "Third claim.")

        result = self.analysis(
            status="partial",
            claims=(self.left, self.right, third),
            statistics=ConflictStatistics(
                source_claims=3,
                candidate_pairs=2,
                evaluated_pairs=1,
                skipped_pairs=1,
            ),
        )

        self.assertEqual(
            result.statistics.candidate_pairs, 2
        )

    def test_42_underreported_candidate_pairs(self):

        third = self.make_claim(3, 3, "Third claim.")

        with self.assertRaisesRegex(
            ValidationError,
            "Cross-document candidate count mismatch",
        ):
            self.analysis(
                claims=(self.left, self.right, third),
                statistics=ConflictStatistics(
                    source_claims=3,
                    candidate_pairs=1,
                    evaluated_pairs=1,
                ),
            )

    def test_43_same_document_pairs_not_counted(self):

        third = self.make_claim(3, 1, "Third claim.")

        with self.assertRaisesRegex(
            ValidationError,
            "Cross-document candidate count mismatch",
        ):
            self.analysis(
                status="partial",
                claims=(self.left, self.right, third),
                statistics=ConflictStatistics(
                    source_claims=3,
                    candidate_pairs=3,
                    evaluated_pairs=1,
                    skipped_pairs=2,
                ),
            )

    def test_44_evidence_document_mismatch(self):

        third = self.make_claim(
            3, 3, "Third claim.",
            evidence_id="E1",
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Evidence belongs to multiple documents",
        ):
            self.analysis(
                status="partial",
                claims=(self.left, self.right, third),
                statistics=ConflictStatistics(
                    source_claims=3,
                    candidate_pairs=3,
                    evaluated_pairs=1,
                    skipped_pairs=2,
                ),
            )

    def test_45_single_document_inventory(self):

        second = self.make_claim(2, 1, "Other claim.")

        result = ConflictAnalysis(
            status="partial",
            claims=(self.left, second),
            statistics=ConflictStatistics(
                source_claims=2,
                omitted_claims=1,
                candidate_pairs=0,
            ),
        )

        self.assertEqual(
            result.statistics.candidate_pairs, 0
        )

    def test_46_multiple_claims_same_evidence(self):

        third = self.make_claim(
            3, 1, "Other.",
            evidence_id="E1",
            start_char=100,
            end_char=106,
        )

        result = self.analysis(
            status="partial",
            claims=(self.left, self.right, third),
            statistics=ConflictStatistics(
                source_claims=3,
                candidate_pairs=2,
                evaluated_pairs=1,
                skipped_pairs=1,
            ),
        )

        self.assertEqual(
            result.statistics.source_claims, 3
        )

    def test_47_large_cross_document_inventory(self):

        claims = tuple(
            self.make_claim(
                number,
                1 if number <= 20 else 2,
                f"Claim number {number}.",
            )
            for number in range(1, 41)
        )

        result = ConflictAnalysis(
            status="partial",
            claims=claims,
            statistics=ConflictStatistics(
                source_claims=40,
                candidate_pairs=400,
                skipped_pairs=400,
            ),
        )

        self.assertEqual(
            result.statistics.candidate_pairs, 400
        )

    def test_48_duplicate_pair_specific_error(self):

        third = self.make_claim(3, 3, "Third claim.")

        reverse = self.finding(
            pair=ClaimPair(
                left=self.right,
                right=self.left,
            )
        )

        with self.assertRaisesRegex(
            ValidationError,
            "Duplicate claim pair",
        ):
            self.analysis(
                status="partial",
                claims=(self.left, self.right, third),
                findings=(self.finding(), reverse),
                statistics=ConflictStatistics(
                    source_claims=3,
                    candidate_pairs=3,
                    evaluated_pairs=2,
                    skipped_pairs=1,
                ),
            )


if __name__ == "__main__":
    unittest.main()

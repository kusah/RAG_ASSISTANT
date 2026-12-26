import unittest

from app.schemas.conflict import (
    SourceClaim,
    MAX_SOURCE_CLAIMS,
    MAX_EVALUATED_PAIRS,
)

from app.services.conflict_analysis_service import (
    select_conflict_pairs,
)

from unittest.mock import Mock, call

from app.schemas.conflict import ClaimPair
from app.schemas.verification import NLIPrediction

from app.services.conflict_analysis_service import (
    score_conflict_pair,
)
from unittest.mock import patch

from app.schemas.conflict import BidirectionalNLIScores

from app.services.conflict_analysis_service import (
    classify_conflict_pair,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)

from app.services.conflict_analysis_service import (
    analyze_conflicts,
)

def make_claim(
    index,
    document_id=1,
    evidence_id=None,
):

    text = f"The record number is {index}."

    return SourceClaim(
        claim_id=f"C{index}",
        evidence_id=evidence_id or f"E{index}",
        document_id=document_id,
        text=text,
        start_char=0,
        end_char=len(text),
    )


class TestConflictPairGeneration(unittest.TestCase):

    def test_empty_claims(self):

        result = select_conflict_pairs(())

        self.assertEqual(result.pairs, ())
        self.assertEqual(result.candidate_pairs, 0)
        self.assertEqual(result.skipped_pairs, 0)

    def test_single_claim(self):

        result = select_conflict_pairs(
            (make_claim(1),)
        )

        self.assertEqual(result.candidate_pairs, 0)

    def test_single_document_excluded(self):

        claims = tuple(
            make_claim(i, 1)
            for i in range(1, 5)
        )

        result = select_conflict_pairs(claims)

        self.assertEqual(result.pairs, ())

    def test_two_document_pair(self):

        result = select_conflict_pairs((
            make_claim(1, 1),
            make_claim(2, 2),
        ))

        self.assertEqual(len(result.pairs), 1)
        self.assertEqual(result.candidate_pairs, 1)
        self.assertEqual(result.skipped_pairs, 0)

    def test_cross_document_pair_count(self):

        claims = (
            make_claim(1, 1),
            make_claim(2, 1),
            make_claim(3, 2),
            make_claim(4, 2),
            make_claim(5, 3),
            make_claim(6, 3),
        )

        result = select_conflict_pairs(claims)

        self.assertEqual(result.candidate_pairs, 12)
        self.assertEqual(len(result.pairs), 12)

    def test_no_same_document_pairs(self):

        claims = (
            make_claim(1, 1),
            make_claim(2, 1),
            make_claim(3, 2),
            make_claim(4, 3),
        )

        result = select_conflict_pairs(claims)

        for pair in result.pairs:

            self.assertNotEqual(
                pair.left.document_id,
                pair.right.document_id,
            )

    def test_no_reversed_duplicate_pairs(self):

        claims = tuple(
            make_claim(i, i)
            for i in range(1, 6)
        )

        result = select_conflict_pairs(claims)

        keys = {
            frozenset((
                pair.left.claim_id,
                pair.right.claim_id,
            ))
            for pair in result.pairs
        }

        self.assertEqual(len(keys), len(result.pairs))

    def test_evaluation_budget(self):

        claims = tuple(
            make_claim(
                i,
                1 if i <= 20 else 2,
            )
            for i in range(1, 41)
        )

        result = select_conflict_pairs(claims)

        self.assertEqual(result.candidate_pairs, 400)

        self.assertEqual(
            len(result.pairs),
            MAX_EVALUATED_PAIRS,
        )

        self.assertEqual(result.skipped_pairs, 380)

    def test_document_pair_balancing(self):

        claims = tuple(
            make_claim(i, ((i - 1) % 3) + 1)
            for i in range(1, 31)
        )

        result = select_conflict_pairs(claims)

        document_pairs = {
            frozenset((
                pair.left.document_id,
                pair.right.document_id,
            ))
            for pair in result.pairs[:3]
        }

        self.assertEqual(len(document_pairs), 3)

    def test_deterministic_selection(self):

        claims = tuple(
            make_claim(i, ((i - 1) % 3) + 1)
            for i in range(1, 11)
        )

        self.assertEqual(
            select_conflict_pairs(claims),
            select_conflict_pairs(claims),
        )

    def test_duplicate_claim_id_rejected(self):

        with self.assertRaises(ValueError):

            select_conflict_pairs((
                make_claim(1, 1),
                make_claim(1, 2),
            ))

    def test_duplicate_source_span_rejected(self):

        first = make_claim(1, 1, "E1")

        second = SourceClaim(
            claim_id="C2",
            evidence_id="E1",
            document_id=1,
            text=first.text,
            start_char=first.start_char,
            end_char=first.end_char,
        )

        with self.assertRaises(ValueError):
            select_conflict_pairs((first, second))

    def test_inconsistent_evidence_document_rejected(self):

        with self.assertRaises(ValueError):

            select_conflict_pairs((
                make_claim(1, 1, "E1"),
                make_claim(2, 2, "E1"),
            ))

    def test_invalid_input_rejected(self):

        with self.assertRaises(TypeError):
            select_conflict_pairs(None)

        with self.assertRaises(TypeError):
            select_conflict_pairs(("not a claim",))

    def test_excessive_source_claims_rejected(self):

        claims = tuple(
            make_claim(i, 1)
            for i in range(1, MAX_SOURCE_CLAIMS + 2)
        )

        with self.assertRaises(ValueError):
            select_conflict_pairs(claims)



class TestBidirectionalConflictScoring(unittest.TestCase):

    def setUp(self):

        self.pair = ClaimPair(
            left=make_claim(1, 1),
            right=make_claim(2, 2),
        )

        self.forward = NLIPrediction(
            entailment=0.02,
            contradiction=0.96,
            neutral=0.02,
        )

        self.reverse = NLIPrediction(
            entailment=0.03,
            contradiction=0.92,
            neutral=0.05,
        )

        self.provider = Mock()

        self.provider.predict.side_effect = [
            self.forward,
            self.reverse,
        ]

    def test_bidirectional_predictions(self):

        scores = score_conflict_pair(
            self.pair,
            self.provider,
        )

        self.assertEqual(scores.forward, self.forward)
        self.assertEqual(scores.reverse, self.reverse)

    def test_premise_hypothesis_order(self):

        score_conflict_pair(
            self.pair,
            self.provider,
        )

        self.assertEqual(
            self.provider.predict.call_args_list,
            [
                call(
                    self.pair.left.text,
                    self.pair.right.text,
                ),
                call(
                    self.pair.right.text,
                    self.pair.left.text,
                ),
            ],
        )

    def test_exactly_two_predictions(self):

        score_conflict_pair(
            self.pair,
            self.provider,
        )

        self.assertEqual(
            self.provider.predict.call_count,
            2,
        )

    def test_invalid_pair_rejected(self):

        with self.assertRaises(TypeError):

            score_conflict_pair(
                None,
                self.provider,
            )

        self.provider.predict.assert_not_called()

    def test_invalid_provider_rejected(self):

        with self.assertRaises(TypeError):

            score_conflict_pair(
                self.pair,
                None,
            )

    def test_invalid_prediction_rejected(self):

        self.provider.predict.side_effect = [
            {"contradiction": 0.99},
        ]

        with self.assertRaises(TypeError):

            score_conflict_pair(
                self.pair,
                self.provider,
            )

        self.assertEqual(
            self.provider.predict.call_count,
            1,
        )

    def test_forward_inference_failure(self):

        self.provider.predict.side_effect = RuntimeError(
            "Inference failed"
        )

        with self.assertRaises(RuntimeError):

            score_conflict_pair(
                self.pair,
                self.provider,
            )

        self.assertEqual(
            self.provider.predict.call_count,
            1,
        )

    def test_reverse_inference_failure(self):

        self.provider.predict.side_effect = [
            self.forward,
            RuntimeError("Reverse inference failed"),
        ]

        with self.assertRaises(RuntimeError):

            score_conflict_pair(
                self.pair,
                self.provider,
            )

        self.assertEqual(
            self.provider.predict.call_count,
            2,
        )


class TestConflictQualification(unittest.TestCase):

    def make_pair(self, first, second):

        return ClaimPair(
            left=SourceClaim(
                claim_id="C1",
                evidence_id="E1",
                document_id=1,
                text=first,
                start_char=0,
                end_char=len(first),
            ),
            right=SourceClaim(
                claim_id="C2",
                evidence_id="E2",
                document_id=2,
                text=second,
                start_char=0,
                end_char=len(second),
            ),
        )

    def make_scores(self, forward, reverse):

        return BidirectionalNLIScores(
            forward=NLIPrediction(
                entailment=0.0,
                contradiction=forward,
                neutral=1.0 - forward,
            ),
            reverse=NLIPrediction(
                entailment=0.0,
                contradiction=reverse,
                neutral=1.0 - reverse,
            ),
        )

    def setUp(self):

        self.pair = self.make_pair(
            "The upload limit is 25 MB.",
            "The upload limit is 50 MB.",
        )

        self.patch_target = (
            "app.services.conflict_analysis_service.predict_b7"
        )

    def test_both_below_threshold(self):

        with patch(self.patch_target) as qualifier:

            finding = classify_conflict_pair(
                self.pair,
                self.make_scores(0.70, 0.75),
            )

        self.assertEqual(
            finding.decision,
            "no_conflict_detected",
        )

        qualifier.assert_not_called()

    def test_directional_disagreement(self):

        for forward, reverse in (
            (0.95, 0.60),
            (0.60, 0.95),
        ):

            with self.subTest(
                forward=forward,
                reverse=reverse,
            ):

                with patch(self.patch_target) as qualifier:

                    finding = classify_conflict_pair(
                        self.pair,
                        self.make_scores(forward, reverse),
                    )

                self.assertEqual(
                    finding.decision,
                    "uncertain",
                )

                qualifier.assert_not_called()

    def test_inclusive_threshold(self):

        with patch(
            self.patch_target,
            return_value={
                "prediction": True,
                "reason": "Comparable claims.",
            },
        ) as qualifier:

            finding = classify_conflict_pair(
                self.pair,
                self.make_scores(0.80, 0.80),
            )

        self.assertEqual(finding.decision, "conflict")
        qualifier.assert_called_once()

    def test_b7_abstention_preserved(self):

        with patch(
            self.patch_target,
            return_value={
                "prediction": None,
                "reason": "Ambiguous context.",
            },
        ):

            finding = classify_conflict_pair(
                self.pair,
                self.make_scores(0.97, 0.96),
            )

        self.assertEqual(finding.decision, "uncertain")

        self.assertEqual(
            finding.reason,
            "Ambiguous context.",
        )

    def test_unexpected_qualification_failure(self):

        with patch(
            self.patch_target,
            side_effect=RuntimeError(
                "Linguistic processing failed."
            ),
        ):

            with self.assertRaises(RuntimeError):

                classify_conflict_pair(
                    self.pair,
                    self.make_scores(0.97, 0.96),
                )

    def test_real_expiration_comparison(self):

        pair = self.make_pair(
            "JWT tokens expire after 30 minutes.",
            "JWT tokens expire after 60 minutes.",
        )

        finding = classify_conflict_pair(
            pair,
            self.make_scores(0.97, 0.96),
        )

        self.assertEqual(finding.decision, "conflict")

    def test_real_retention_comparison(self):

        pair = self.make_pair(
            "Database backups are retained for 30 days.",
            "Database backups are retained for 90 days.",
        )

        finding = classify_conflict_pair(
            pair,
            self.make_scores(0.97, 0.96),
        )

        self.assertEqual(finding.decision, "conflict")

    def test_real_distinct_entity_comparison(self):

        pair = self.make_pair(
            "The production server has 32 GB of RAM.",
            "The development server has 8 GB of RAM.",
        )

        finding = classify_conflict_pair(
            pair,
            self.make_scores(0.97, 0.96),
        )

        self.assertEqual(finding.decision, "uncertain")

    def test_real_semantic_qualification(self):

        pair = self.make_pair(
            "Some servers have 8 GB of RAM.",
            "Some servers have 16 GB of RAM.",
        )

        finding = classify_conflict_pair(
            pair,
            self.make_scores(0.97, 0.96),
        )

        self.assertEqual(finding.decision, "uncertain")



class TestConflictOrchestration(unittest.TestCase):

    def setUp(self):

        self.provider = Mock()

        self.negative = NLIPrediction(
            entailment=0.10,
            contradiction=0.10,
            neutral=0.80,
        )

        self.positive = NLIPrediction(
            entailment=0.02,
            contradiction=0.96,
            neutral=0.02,
        )

        self.provider.predict.return_value = self.negative

        self.module = (
            "app.services.conflict_analysis_service"
        )

    def make_context(self, *documents):

        items = tuple(

            EvidenceItem(
                evidence_id=f"E{index}",
                chunk_id=f"chunk_{index}",
                document_id=index,
                document_name=f"document_{index}.pdf",
                page_number=1,
                chunk_index=0,
                text=text,
                reranker_score=1.0,
            )

            for index, text in enumerate(
                documents,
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

    def test_empty_context(self):

        result = analyze_conflicts(
            self.make_context(),
            self.provider,
        )

        self.assertEqual(result.status, "not_applicable")
        self.assertEqual(result.findings, ())
        self.provider.predict.assert_not_called()

    def test_single_document(self):

        with patch(
            f"{self.module}.extract_source_claims"
        ) as extractor:

            result = analyze_conflicts(
                self.make_context(
                    "The upload limit is 25 MB."
                ),
                self.provider,
            )

        self.assertEqual(result.status, "not_applicable")

        extractor.assert_not_called()

        self.provider.predict.assert_not_called()

    def test_completed_analysis(self):

        result = analyze_conflicts(
            self.make_context(
                "The upload limit is 25 MB.",
                "The upload limit is 25 MB.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "completed")

        self.assertEqual(
            result.statistics.candidate_pairs,
            1,
        )

        self.assertEqual(
            result.statistics.evaluated_pairs,
            1,
        )

        self.assertEqual(
            result.no_conflict_detected_count,
            1,
        )

        self.assertEqual(
            self.provider.predict.call_count,
            2,
        )

    def test_verified_conflict(self):

        self.provider.predict.return_value = self.positive

        result = analyze_conflicts(
            self.make_context(
                "JWT tokens expire after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "completed")

        self.assertEqual(
            result.verified_conflict_count,
            1,
        )

    def test_directionally_uncertain_analysis(self):

        self.provider.predict.side_effect = [
            self.positive,
            self.negative,
        ]

        result = analyze_conflicts(
            self.make_context(
                "The upload limit is 25 MB.",
                "The upload limit is 50 MB.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "completed")

        self.assertEqual(result.uncertain_count, 1)

        self.assertEqual(
            result.statistics.failed_pairs,
            0,
        )

    def test_partial_inference_failure(self):

        self.provider.predict.side_effect = [
            RuntimeError("Inference failed."),
            self.negative,
            self.negative,
        ]

        result = analyze_conflicts(
            self.make_context(
                "Authentication is required. "
                "The upload limit is 25 MB.",
                "The upload limit is 50 MB.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "partial")

        self.assertEqual(
            result.statistics.candidate_pairs,
            2,
        )

        self.assertEqual(
            result.statistics.failed_pairs,
            1,
        )

        self.assertEqual(
            result.statistics.evaluated_pairs,
            1,
        )

    def test_all_inference_attempts_fail(self):

        self.provider.predict.side_effect = RuntimeError(
            "Inference failed."
        )

        result = analyze_conflicts(
            self.make_context(
                "The upload limit is 25 MB.",
                "The upload limit is 50 MB.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "failed")
        self.assertEqual(result.findings, ())

        self.assertEqual(
            result.statistics.failed_pairs,
            1,
        )

    def test_pair_evaluation_budget(self):

        first = " ".join(
            f"The first record is {i}."
            for i in range(5)
        )

        second = " ".join(
            f"The second record is {i}."
            for i in range(5)
        )

        result = analyze_conflicts(
            self.make_context(first, second),
            self.provider,
        )

        self.assertEqual(result.status, "partial")

        self.assertEqual(
            result.statistics.candidate_pairs,
            25,
        )

        self.assertEqual(
            result.statistics.evaluated_pairs,
            20,
        )

        self.assertEqual(
            result.statistics.skipped_pairs,
            5,
        )

        self.assertEqual(
            self.provider.predict.call_count,
            40,
        )

    def test_omitted_claims_reported(self):

        result = analyze_conflicts(
            self.make_context(
                "Is authentication required? "
                "Authentication is mandatory.",
                "Authentication is required.",
            ),
            self.provider,
        )

        self.assertEqual(result.status, "partial")

        self.assertEqual(
            result.statistics.omitted_claims,
            1,
        )

        self.assertEqual(
            result.statistics.evaluated_pairs,
            1,
        )

    def test_no_pairs_after_claim_omission(self):

        with patch(
            f"{self.module}.get_nli_provider"
        ) as factory:

            result = analyze_conflicts(
                self.make_context(
                    "Is authentication required?",
                    "Authentication is mandatory.",
                )
            )

        self.assertEqual(result.status, "partial")

        self.assertEqual(
            result.statistics.candidate_pairs,
            0,
        )

        self.assertEqual(
            result.statistics.omitted_claims,
            1,
        )

        factory.assert_not_called()

    def test_provider_unavailable(self):

        with patch(
            f"{self.module}.get_nli_provider",
            side_effect=RuntimeError(
                "Provider unavailable."
            ),
        ):

            result = analyze_conflicts(
                self.make_context(
                    "The upload limit is 25 MB.",
                    "The upload limit is 50 MB.",
                ),
            )

        self.assertEqual(result.status, "failed")

        self.assertEqual(
            result.statistics.skipped_pairs,
            1,
        )

        self.assertEqual(
            result.statistics.failed_pairs,
            0,
        )

    def test_extraction_failure(self):

        with patch(
            f"{self.module}.extract_source_claims",
            side_effect=RuntimeError(
                "Extraction failed."
            ),
        ):

            result = analyze_conflicts(
                self.make_context(
                    "Authentication is required.",
                    "Authentication is optional.",
                ),
                self.provider,
            )

        self.assertEqual(result.status, "failed")

        self.provider.predict.assert_not_called()

    def test_invalid_context_rejected(self):

        with self.assertRaises(TypeError):

            analyze_conflicts(
                None,
                self.provider,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)

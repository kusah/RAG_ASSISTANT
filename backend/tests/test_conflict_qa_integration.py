import unittest
import json

from pydantic import ValidationError

from app.schemas.conflict import (
    SourceClaim,
    ClaimPair,
    BidirectionalNLIScores,
    ConflictFinding,
    ConflictStatistics,
    ConflictAnalysis,
)

from app.schemas.verification import NLIPrediction

from app.schemas.verified_answer import VerifiedAnswer

from app.schemas.verified_qa import (
    QAEvidence,
    RetrievalStatistics,
    PipelineTimings,
    VerifiedQAResponse,
)


class TestConflictQAIntegration(unittest.TestCase):

    def setUp(self):

        self.first = self.make_evidence(
            1, "The PDF upload limit is 25 MB."
        )

        self.second = self.make_evidence(
            2, "The PDF upload limit is 50 MB."
        )

        self.evidence = (
            self.first,
            self.second,
        )

        self.left = self.make_claim(self.first)
        self.right = self.make_claim(self.second)

    def make_evidence(self, number, text):

        return QAEvidence(
            evidence_id=f"E{number}",
            document_id=number,
            document_name=f"document_{number}.pdf",
            page_number=1,
            chunk_index=0,
            text=text,
            reranker_score=0.95,
        )

    def make_claim(self, evidence):

        return SourceClaim(
            claim_id=f"C{evidence.document_id}",
            evidence_id=evidence.evidence_id,
            document_id=evidence.document_id,
            text=evidence.text,
            start_char=0,
            end_char=len(evidence.text),
        )

    def make_analysis(
        self,
        left=None,
        right=None,
        decision="conflict",
        elapsed_ms=10.0,
    ):

        left = self.left if left is None else left
        right = self.right if right is None else right

        prediction = NLIPrediction(
            entailment=0.02,
            contradiction=0.96,
            neutral=0.02,
        )

        finding = ConflictFinding(
            pair=ClaimPair(
                left=left,
                right=right,
            ),
            scores=BidirectionalNLIScores(
                forward=prediction,
                reverse=prediction,
            ),
            decision=decision,
            reason="Synthetic integration fixture.",
        )

        return ConflictAnalysis(
            status="completed",
            claims=(left, right),
            findings=(finding,),
            statistics=ConflictStatistics(
                source_claims=2,
                candidate_pairs=1,
                evaluated_pairs=1,
            ),
            elapsed_ms=elapsed_ms,
        )

    def make_timings(
        self,
        conflict_ms=0.0,
        total_ms=100.0,
    ):

        return PipelineTimings(
            retrieval_ms=10.0,
            context_ms=5.0,
            generation_ms=20.0,
            verification_ms=5.0,
            filtering_ms=1.0,
            conflict_analysis_ms=conflict_ms,
            total_ms=total_ms,
        )

    def make_response(
        self,
        analysis=None,
        evidence=None,
        timings=None,
    ):

        if evidence is None:
            evidence = self.evidence

        if timings is None:

            timings = self.make_timings(
                conflict_ms=(
                    analysis.elapsed_ms
                    if analysis is not None
                    else 0.0
                )
            )

        data = {
            "question": "What is the PDF upload limit?",
            "answer": VerifiedAnswer(
                status="insufficient_evidence",
                total_claims=0,
            ),
            "evidence": evidence,
            "retrieval": RetrievalStatistics(
                retrieved_candidates=len(evidence),
                selected_evidence=len(evidence),
                omitted_chunks=0,
                total_characters=sum(
                    len(item.text)
                    for item in evidence
                ),
            ),
            "timings": timings,
        }

        if analysis is not None:
            data["conflict_analysis"] = analysis

        return VerifiedQAResponse(**data)

    def test_01_backward_compatible_default(self):

        response = self.make_response()

        self.assertEqual(
            response.conflict_analysis.status,
            "not_run",
        )

        self.assertEqual(
            response.timings.conflict_analysis_ms,
            0.0,
        )

    def test_02_valid_completed_analysis(self):

        response = self.make_response(
            self.make_analysis()
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "completed",
        )

        self.assertEqual(
            response.conflict_analysis.verified_conflict_count,
            1,
        )

    def test_03_answer_status_remains_independent(self):

        response = self.make_response(
            self.make_analysis()
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertFalse(
            response.answer.source_conflict
        )

        self.assertEqual(
            response.conflict_analysis.verified_conflict_count,
            1,
        )

    def test_04_unknown_evidence_rejected(self):

        left = self.left.model_copy(
            update={"evidence_id": "E99"}
        )

        with self.assertRaisesRegex(
            ValidationError,
            "unavailable evidence",
        ):
            self.make_response(
                self.make_analysis(left=left)
            )

    def test_05_document_mismatch_rejected(self):

        left = self.left.model_copy(
            update={"document_id": 99}
        )

        with self.assertRaisesRegex(
            ValidationError,
            "document mismatch",
        ):
            self.make_response(
                self.make_analysis(left=left)
            )

    def test_06_modified_text_rejected(self):

        left = self.left.model_copy(
            update={
                "text": self.left.text.replace(
                    "25 MB", "99 MB"
                )
            }
        )

        with self.assertRaisesRegex(
            ValidationError,
            "text does not match",
        ):
            self.make_response(
                self.make_analysis(left=left)
            )

    def test_07_out_of_bounds_offsets_rejected(self):

        left = self.left.model_copy(
            update={
                "start_char": 1,
                "end_char": self.left.end_char + 1,
            }
        )

        with self.assertRaisesRegex(
            ValidationError,
            "exceed evidence bounds",
        ):
            self.make_response(
                self.make_analysis(left=left)
            )

    def test_08_no_evidence_default(self):

        response = self.make_response(
            evidence=()
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "not_run",
        )

    def test_09_completed_without_evidence_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_response(
                self.make_analysis(),
                evidence=(),
            )

    def test_10_single_document_not_applicable(self):

        response = self.make_response(
            ConflictAnalysis(
                status="not_applicable"
            ),
            evidence=(self.first,),
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "not_applicable",
        )

    def test_11_single_document_completed_rejected(self):

        with self.assertRaisesRegex(
            ValidationError,
            "multiple evidence documents",
        ):
            self.make_response(
                self.make_analysis(),
                evidence=(self.first,),
            )

    def test_12_invalid_not_applicable_rejected(self):

        with self.assertRaisesRegex(
            ValidationError,
            "Multiple evidence documents",
        ):
            self.make_response(
                ConflictAnalysis(
                    status="not_applicable"
                )
            )

    def test_13_timing_includes_conflict_analysis(self):

        timings = self.make_timings(
            conflict_ms=10.0
        )

        self.assertEqual(
            timings.component_total_ms,
            51.0,
        )

    def test_14_total_timing_budget_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_timings(
                conflict_ms=10.0,
                total_ms=50.0,
            )

    def test_15_analysis_timing_mismatch_rejected(self):

        with self.assertRaisesRegex(
            ValidationError,
            "Conflict analysis timing mismatch",
        ):
            self.make_response(
                self.make_analysis(),
                timings=self.make_timings(
                    conflict_ms=5.0
                ),
            )

    def test_16_negative_conflict_timing_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_timings(
                conflict_ms=-1.0
            )

    def test_17_nonfinite_conflict_timing_rejected(self):

        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_timings(
                        conflict_ms=value
                    )

    def test_18_uncertain_finding_preserved(self):

        response = self.make_response(
            self.make_analysis(
                decision="uncertain"
            )
        )

        self.assertEqual(
            response.conflict_analysis.uncertain_count,
            1,
        )

        self.assertEqual(
            response.conflict_analysis.potential_conflict_count,
            1,
        )

        self.assertEqual(
            response.conflict_analysis.verified_conflict_count,
            0,
        )

    def test_19_serialization(self):

        response = self.make_response(
            self.make_analysis()
        )

        data = json.loads(
            response.model_dump_json()
        )

        self.assertEqual(
            data["conflict_analysis"]["status"],
            "completed",
        )

        self.assertEqual(
            data["timings"]["conflict_analysis_ms"],
            10.0,
        )

        self.assertEqual(
            data["conflict_analysis"]["verified_conflict_count"],
            1,
        )

        claim = data["conflict_analysis"]["claims"][0]

        for field in (
            "filepath",
            "user_id",
            "sha256_hash",
            "ingestion_id",
            "chunk_id",
        ):

            self.assertNotIn(field, claim)

    def test_20_response_immutability(self):

        response = self.make_response(
            self.make_analysis()
        )

        with self.assertRaises(ValidationError):

            response.conflict_analysis = (
                ConflictAnalysis()
            )


if __name__ == "__main__":
    unittest.main()

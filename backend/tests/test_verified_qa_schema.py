
import json
import unittest

from pydantic import ValidationError

from app.schemas.verified_qa import (
    QAEvidence,
    RetrievalStatistics,
    PipelineTimings,
    VerifiedQAResponse,
)

from app.schemas.verified_answer import VerifiedAnswer

from app.schemas.verification import (
    NLIPrediction,
    EvidenceVerification,
    ClaimVerification,
)

class TestVerifiedQASchema(unittest.TestCase):

    def setUp(self):

        self.text = (
            "The maximum PDF upload size is 25 MB."
        )

        self.evidence = self.make_evidence()

        self.statistics = self.make_statistics()

        self.timings = self.make_timings()

        self.claim = self.make_claim()

        self.answer = VerifiedAnswer(
            status="verified",
            supported_claims=(self.claim,),
            total_claims=1,
        )

    # -----------------------------------------
    # Test fixture builders
    # -----------------------------------------

    def make_evidence(self, **overrides):

        data = {
            "evidence_id": "E1",
            "document_id": 1,
            "document_name": "example.pdf",
            "page_number": 1,
            "chunk_index": 0,
            "text": self.text,
            "reranker_score": 0.95,
        }

        data.update(overrides)

        return QAEvidence(**data)

    def make_statistics(self, **overrides):

        data = {
            "retrieved_candidates": 1,
            "selected_evidence": 1,
            "omitted_chunks": 0,
            "total_characters": len(self.text),
        }

        data.update(overrides)

        return RetrievalStatistics(**data)

    def make_timings(self, **overrides):

        data = {
            "retrieval_ms": 100.0,
            "context_ms": 5.0,
            "generation_ms": 500.0,
            "verification_ms": 40.0,
            "filtering_ms": 1.0,
            "total_ms": 650.0,
        }

        data.update(overrides)

        return PipelineTimings(**data)

    def make_claim(
        self,
        text=None,
        status="supported",
        evidence_id="E1",
    ):

        probabilities = {
            "supported": (0.95, 0.02, 0.03),
            "unsupported": (0.05, 0.05, 0.90),
            "contradicted": (0.02, 0.96, 0.02),
        }

        entailment, contradiction, neutral = (
            probabilities[status]
        )

        return ClaimVerification(
            claim=text or self.text,
            status=status,
            evidence_results=(
                EvidenceVerification(
                    evidence_id=evidence_id,
                    prediction=NLIPrediction(
                        entailment=entailment,
                        contradiction=contradiction,
                        neutral=neutral,
                    ),
                ),
            ),
        )

    def make_response(self, **overrides):

        data = {
            "question": "What is the upload limit?",
            "answer": self.answer,
            "evidence": (self.evidence,),
            "retrieval": self.statistics,
            "timings": self.timings,
        }

        data.update(overrides)

        return VerifiedQAResponse(**data)

    # =========================================
    # QAEvidence tests: 12
    # =========================================

    def test_01_valid_evidence(self):

        self.assertEqual(
            self.evidence.evidence_id, "E1"
        )

        self.assertEqual(
            self.evidence.document_id, 1
        )

        self.assertEqual(
            self.evidence.text, self.text
        )

    def test_02_invalid_evidence_id(self):

        for value in ("E0", "E01", "X1", "", "E-1"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        evidence_id=value
                    )

    def test_03_invalid_document_id(self):

        for value in (0, -1, True, "1"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        document_id=value
                    )

    def test_04_invalid_page_number(self):

        for value in (0, -1, True, "1"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        page_number=value
                    )

    def test_05_invalid_chunk_index(self):

        for value in (-1, True, "0"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        chunk_index=value
                    )

    def test_06_blank_document_name(self):

        for value in ("", "   ", "\n\t"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        document_name=value
                    )

    def test_07_blank_evidence_text(self):

        for value in ("", "   ", "\n\t"):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(text=value)

    def test_08_evidence_text_length_boundary(self):

        evidence = self.make_evidence(
            text="a" * 50000
        )

        self.assertEqual(
            len(evidence.text), 50000
        )

        with self.assertRaises(ValidationError):

            self.make_evidence(
                text="a" * 50001
            )

    def test_09_nonfinite_reranker_score(self):

        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
        ):

            with self.subTest(value=value):

                with self.assertRaises(ValidationError):

                    self.make_evidence(
                        reranker_score=value
                    )

    def test_10_negative_reranker_score_allowed(self):

        evidence = self.make_evidence(
            reranker_score=-3.5
        )

        self.assertEqual(
            evidence.reranker_score, -3.5
        )

    def test_11_extra_evidence_field_rejected(self):

        with self.assertRaises(ValidationError):

            self.make_evidence(
                filepath="private/document.pdf"
            )

    def test_12_evidence_is_immutable(self):

        with self.assertRaises(ValidationError):

            self.evidence.text = "Modified evidence"

    # =========================================
    # RetrievalStatistics tests: 8
    # =========================================

    def test_13_valid_retrieval_statistics(self):

        self.assertEqual(
            self.statistics.selected_evidence, 1
        )

        self.assertEqual(
            self.statistics.total_characters,
            len(self.text),
        )

    def test_14_empty_retrieval_statistics(self):

        result = self.make_statistics(
            retrieved_candidates=0,
            selected_evidence=0,
            omitted_chunks=0,
            total_characters=0,
        )

        self.assertEqual(
            result.selected_evidence, 0
        )

    def test_15_all_candidates_omitted(self):

        result = self.make_statistics(
            retrieved_candidates=5,
            selected_evidence=0,
            omitted_chunks=5,
            total_characters=0,
        )

        self.assertEqual(
            result.omitted_chunks, 5
        )

    def test_16_inconsistent_retrieval_counts(self):

        with self.assertRaises(ValidationError):

            self.make_statistics(
                retrieved_candidates=5,
                selected_evidence=2,
                omitted_chunks=1,
            )

    def test_17_negative_retrieval_values(self):

        for field in (
            "retrieved_candidates",
            "selected_evidence",
            "omitted_chunks",
            "total_characters",
        ):

            with self.subTest(field=field):

                with self.assertRaises(ValidationError):

                    self.make_statistics(
                        **{field: -1}
                    )

    def test_18_retrieval_upper_boundaries(self):

        result = self.make_statistics(
            retrieved_candidates=100,
            selected_evidence=20,
            omitted_chunks=80,
            total_characters=50000,
        )

        self.assertEqual(
            result.selected_evidence, 20
        )

        invalid_cases = (
            {
                "retrieved_candidates": 101,
                "selected_evidence": 20,
                "omitted_chunks": 81,
            },
            {
                "retrieved_candidates": 21,
                "selected_evidence": 21,
                "omitted_chunks": 0,
            },
            {
                "retrieved_candidates": 101,
                "selected_evidence": 0,
                "omitted_chunks": 101,
                "total_characters": 0,
            },
            {
                "total_characters": 50001,
            },
        )

        for overrides in invalid_cases:

            with self.subTest(overrides=overrides):

                with self.assertRaises(ValidationError):

                    self.make_statistics(**overrides)

    def test_19_empty_evidence_with_characters(self):

        with self.assertRaises(ValidationError):

            self.make_statistics(
                retrieved_candidates=0,
                selected_evidence=0,
                omitted_chunks=0,
                total_characters=100,
            )

    def test_20_insufficient_character_count(self):

        with self.assertRaises(ValidationError):

            self.make_statistics(
                retrieved_candidates=2,
                selected_evidence=2,
                omitted_chunks=0,
                total_characters=1,
            )

    # =========================================
    # PipelineTimings tests: 8
    # =========================================

    def test_21_valid_pipeline_timings(self):

        self.assertEqual(
            self.timings.component_total_ms,
            646.0,
        )

        self.assertEqual(
            self.timings.total_ms, 650.0
        )

    def test_22_zero_timings(self):

        result = PipelineTimings(
            retrieval_ms=0.0,
            context_ms=0.0,
            generation_ms=0.0,
            verification_ms=0.0,
            filtering_ms=0.0,
            total_ms=0.0,
        )

        self.assertEqual(
            result.component_total_ms, 0.0
        )

    def test_23_negative_timings(self):

        for field in (
            "retrieval_ms",
            "context_ms",
            "generation_ms",
            "verification_ms",
            "filtering_ms",
            "total_ms",
        ):

            with self.subTest(field=field):

                with self.assertRaises(ValidationError):

                    self.make_timings(
                        **{field: -1.0}
                    )

    def test_24_nonfinite_timings(self):

        for field in (
            "retrieval_ms",
            "context_ms",
            "generation_ms",
            "verification_ms",
            "filtering_ms",
            "total_ms",
        ):

            for value in (
                float("nan"),
                float("inf"),
                float("-inf"),
            ):

                with self.subTest(
                    field=field,
                    value=value,
                ):

                    with self.assertRaises(
                        ValidationError
                    ):

                        self.make_timings(
                            **{field: value}
                        )

    def test_25_components_exceed_total(self):

        with self.assertRaises(ValidationError):

            self.make_timings(
                total_ms=645.0
            )

    def test_26_components_equal_total(self):

        result = self.make_timings(
            total_ms=646.0
        )

        self.assertEqual(
            result.component_total_ms,
            result.total_ms,
        )

    def test_27_floating_point_tolerance(self):

        result = self.make_timings(
            total_ms=645.9995
        )

        self.assertAlmostEqual(
            result.component_total_ms,
            646.0,
        )

        with self.assertRaises(ValidationError):

            self.make_timings(
                total_ms=645.998
            )

    def test_28_timing_serialization(self):

        data = self.timings.model_dump()

        self.assertIn(
            "component_total_ms", data
        )

        self.assertEqual(
            data["component_total_ms"], 646.0
        )

    # =========================================
    # VerifiedQAResponse tests: 12
    # =========================================

    def test_29_complete_verified_response(self):

        response = self.make_response()

        self.assertEqual(
            response.answer.status, "verified"
        )

        self.assertEqual(
            response.supported_count, 1
        )

        self.assertEqual(
            response.rejected_count, 0
        )

        self.assertEqual(
            response.conflicting_count, 0
        )

        self.assertEqual(
            response.support_ratio, 1.0
        )

    def test_30_empty_evidence_abstention(self):

        response = self.make_response(
            answer=VerifiedAnswer(
                status="insufficient_evidence",
                total_claims=0,
            ),
            evidence=(),
            retrieval=self.make_statistics(
                retrieved_candidates=0,
                selected_evidence=0,
                omitted_chunks=0,
                total_characters=0,
            ),
            timings=PipelineTimings(
                retrieval_ms=5.0,
                context_ms=0.0,
                generation_ms=0.0,
                verification_ms=0.0,
                filtering_ms=0.0,
                total_ms=6.0,
            ),
        )

        self.assertEqual(
            response.support_ratio, 0.0
        )

        self.assertEqual(
            response.answer.total_claims, 0
        )

    def test_31_partial_answer(self):

        rejected = self.make_claim(
            text="Excel uploads are supported.",
            status="unsupported",
        )

        answer = VerifiedAnswer(
            status="partially_verified",
            supported_claims=(self.claim,),
            rejected_claims=(rejected,),
            total_claims=2,
        )

        response = self.make_response(
            answer=answer
        )

        self.assertEqual(
            response.support_ratio, 0.5
        )

        self.assertEqual(
            response.rejected_count, 1
        )

    def test_32_source_conflict_preserved(self):

        answer = VerifiedAnswer(
            status="conflicting_evidence",
            source_conflict=True,
            supported_claims=(self.claim,),
            total_claims=1,
        )

        response = self.make_response(
            answer=answer
        )

        self.assertTrue(
            response.answer.source_conflict
        )

        self.assertEqual(
            response.answer.status,
            "conflicting_evidence",
        )

    def test_33_question_boundaries(self):

        for value in ("", "   ", "a" * 4001):

            with self.subTest(length=len(value)):

                with self.assertRaises(ValidationError):

                    self.make_response(
                        question=value
                    )

        response = self.make_response(
            question="a" * 4000
        )

        self.assertEqual(
            len(response.question), 4000
        )

    def test_34_evidence_count_mismatch(self):

        with self.assertRaises(ValidationError):

            self.make_response(evidence=())

    def test_35_character_count_mismatch(self):

        with self.assertRaises(ValidationError):

            self.make_response(
                retrieval=self.make_statistics(
                    total_characters=999
                )
            )

    def test_36_duplicate_evidence_ids(self):

        duplicate = self.make_evidence(
            evidence_id="E1",
            chunk_index=1,
        )

        with self.assertRaises(ValidationError):

            self.make_response(
                evidence=(
                    self.evidence,
                    duplicate,
                ),
                retrieval=self.make_statistics(
                    retrieved_candidates=2,
                    selected_evidence=2,
                    total_characters=(
                        len(self.text) * 2
                    ),
                ),
            )

    def test_37_duplicate_evidence_chunks(self):

        duplicate = self.make_evidence(
            evidence_id="E2",
            chunk_index=0,
        )

        with self.assertRaises(ValidationError):

            self.make_response(
                evidence=(
                    self.evidence,
                    duplicate,
                ),
                retrieval=self.make_statistics(
                    retrieved_candidates=2,
                    selected_evidence=2,
                    total_characters=(
                        len(self.text) * 2
                    ),
                ),
            )

    def test_38_claim_without_evidence(self):

        with self.assertRaises(ValidationError):

            self.make_response(
                evidence=(),
                retrieval=self.make_statistics(
                    retrieved_candidates=0,
                    selected_evidence=0,
                    omitted_chunks=0,
                    total_characters=0,
                ),
            )

    def test_39_unavailable_citations(self):

        for status in (
            "supported",
            "unsupported",
            "contradicted",
            "conflicting",
        ):

            with self.subTest(status=status):

                if status == "conflicting":

                    claim = ClaimVerification(
                        claim=self.text,
                        status="conflicting",
                        evidence_results=(
                            self.claim.evidence_results[0],
                            EvidenceVerification(
                                evidence_id="E99",
                                prediction=NLIPrediction(
                                    entailment=0.02,
                                    contradiction=0.96,
                                    neutral=0.02,
                                ),
                            ),
                        ),
                    )

                    answer = VerifiedAnswer(
                        status="conflicting_evidence",
                        conflicting_claims=(claim,),
                        total_claims=1,
                    )

                else:

                    claim = self.make_claim(
                        status=status,
                        evidence_id="E99",
                    )

                    if status == "supported":

                        answer = VerifiedAnswer(
                            status="verified",
                            supported_claims=(claim,),
                            total_claims=1,
                        )

                    else:

                        answer = VerifiedAnswer(
                            status="insufficient_evidence",
                            rejected_claims=(claim,),
                            total_claims=1,
                        )

                with self.assertRaises(ValidationError):

                    self.make_response(answer=answer)

    def test_40_response_serialization_and_immutability(self):

        response = self.make_response()

        data = json.loads(
            response.model_dump_json()
        )

        self.assertEqual(
            data["supported_count"], 1
        )

        self.assertEqual(
            data["rejected_count"], 0
        )

        self.assertEqual(
            data["conflicting_count"], 0
        )

        self.assertEqual(
            data["support_ratio"], 1.0
        )

        self.assertEqual(
            data["timings"]["component_total_ms"],
            646.0,
        )

        self.assertEqual(
            data["evidence"][0]["page_number"],
            1,
        )

        self.assertNotIn(
            "filepath", data["evidence"][0]
        )

        self.assertNotIn(
            "user_id", data["evidence"][0]
        )

        with self.assertRaises(ValidationError):

            response.question = "Modified question"

if __name__ == "__main__":

    unittest.main()
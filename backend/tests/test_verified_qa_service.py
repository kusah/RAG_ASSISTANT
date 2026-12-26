
import unittest

from unittest.mock import Mock, patch

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.schemas.verification import NLIPrediction

from app.schemas.verified_qa import VerifiedQAResponse

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.retrieval_authorization_service import (
    DocumentAccessError,
)

from app.services.verified_qa_service import (
    answer_question,
)

from app.schemas.conflict import ConflictAnalysis

from app.services.conflict_analysis_service import (
    analyze_conflicts as run_conflicts,
)


MODULE = "app.services.verified_qa_service"


class TestVerifiedQAService(unittest.TestCase):

    def setUp(self):

        self.db = Mock()

        self.query = "What is the upload limit?"

        self.text = (
            "The maximum PDF upload size is 25 MB."
        )

        self.item = self.make_item()

        self.context = self.make_context(
            self.item
        )

        self.generated = self.make_answer(
            self.make_claim()
        )

        self.provider = Mock()

        self.provider.predict.return_value = (
            self.make_prediction("supported")
        )

        self.retrieval = self.start_patch(
            "search_reranked_chunks",
            return_value=[Mock()],
        )

        self.context_builder = self.start_patch(
            "build_evidence_context",
            return_value=self.context,
        )

        self.generation = self.start_patch(
            "generate_structured_answer",
            return_value=self.generated,
        )

        self.nli = self.start_patch(
            "get_nli_provider",
            return_value=self.provider,
        )

    # =========================================
    # Fixture helpers
    # =========================================

    def start_patch(self, name, **kwargs):

        patcher = patch(
            f"{MODULE}.{name}",
            **kwargs,
        )

        mocked = patcher.start()

        self.addCleanup(patcher.stop)

        return mocked

    def make_item(self, **overrides):

        data = {
            "evidence_id": "E1",
            "chunk_id": "synthetic_chunk_0",
            "document_id": 1,
            "document_name": "example.pdf",
            "page_number": 3,
            "chunk_index": 0,
            "text": self.text,
            "reranker_score": 0.95,
        }

        data.update(overrides)

        return EvidenceItem(**data)

    def make_context(
        self,
        *items,
        omitted_chunks=0,
    ):

        return EvidenceContext(
            items=tuple(items),
            total_characters=sum(
                len(item.text)
                for item in items
            ),
            omitted_chunks=omitted_chunks,
        )

    def make_claim(
        self,
        text=None,
        evidence_ids=None,
    ):

        return AnswerClaim(
            claim=(
                self.text
                if text is None
                else text
            ),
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

    def make_prediction(self, status):

        values = {
            "supported": (0.95, 0.02, 0.03),
            "unsupported": (0.05, 0.05, 0.90),
            "contradicted": (0.02, 0.96, 0.02),
        }

        entailment, contradiction, neutral = (
            values[status]
        )

        return NLIPrediction(
            entailment=entailment,
            contradiction=contradiction,
            neutral=neutral,
        )

    def run_pipeline(self, **overrides):

        data = {
            "db": self.db,
            "query": self.query,
            "user_id": 1,
        }

        data.update(overrides)

        return answer_question(**data)

    def assert_no_pipeline_calls(self):

        self.retrieval.assert_not_called()

        self.context_builder.assert_not_called()

        self.generation.assert_not_called()

        self.nli.assert_not_called()

    def assert_invalid_input(
        self,
        exception=ValueError,
        **overrides,
    ):

        with self.assertRaises(exception):

            self.run_pipeline(**overrides)

        self.assert_no_pipeline_calls()

    # =========================================
    # Input validation: 12 tests
    # =========================================

    def test_01_non_string_query(self):

        for value in (None, 123, True, []):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    exception=TypeError,
                    query=value,
                )

    def test_02_empty_query(self):

        self.assert_invalid_input(query="")

    def test_03_whitespace_query(self):

        self.assert_invalid_input(
            query=" \n\t "
        )

    def test_04_oversized_query(self):

        self.assert_invalid_input(
            query="a" * 4001
        )

    def test_05_invalid_user_id(self):

        for value in (0, -1, True, "1", None):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    user_id=value
                )

    def test_06_invalid_document_id(self):

        for value in (0, -1, True, "1"):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    document_id=value
                )

    def test_07_invalid_top_k(self):

        for value in (0, -1, True, "5"):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    top_k=value
                )

    def test_08_invalid_candidate_k(self):

        for value in (0, -1, True, "20"):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    candidate_k=value
                )

    def test_09_invalid_rerank_k(self):

        for value in (0, -1, True, "10"):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    rerank_k=value
                )

    def test_10_invalid_context_aware(self):

        for value in (1, "true", None):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    exception=TypeError,
                    context_aware=value,
                )

    def test_11_invalid_k_order(self):

        for values in (
            {
                "top_k": 11,
                "rerank_k": 10,
            },
            {
                "rerank_k": 21,
                "candidate_k": 20,
            },
        ):

            with self.subTest(values=values):

                self.assert_invalid_input(
                    **values
                )

    def test_12_candidate_limit_exceeded(self):

        self.assert_invalid_input(
            candidate_k=101
        )

    # =========================================
    # Service interactions: 8 tests
    # =========================================

    def test_13_default_retrieval_parameters(self):

        self.run_pipeline()

        self.retrieval.assert_called_once_with(
            db=self.db,
            query=self.query,
            user_id=1,
            document_id=None,
            top_k=5,
            candidate_k=20,
            rerank_k=10,
            context_aware=False,
        )

    def test_14_custom_retrieval_parameters(self):

        self.run_pipeline(
            document_id=1,
            top_k=3,
            candidate_k=30,
            rerank_k=15,
            context_aware=True,
        )

        self.retrieval.assert_called_once_with(
            db=self.db,
            query=self.query,
            user_id=1,
            document_id=1,
            top_k=3,
            candidate_k=30,
            rerank_k=15,
            context_aware=True,
        )

    def test_15_query_normalization(self):

        response = self.run_pipeline(
            query=f"  {self.query} \n"
        )

        self.assertEqual(
            response.question,
            self.query,
        )

        self.assertEqual(
            self.retrieval.call_args.kwargs["query"],
            self.query,
        )

        self.assertEqual(
            self.generation.call_args.kwargs["query"],
            self.query,
        )

    def test_16_context_builder_arguments(self):

        self.run_pipeline()

        self.context_builder.assert_called_once_with(
            db=self.db,
            user_id=1,
            candidates=self.retrieval.return_value,
        )

    def test_17_generation_arguments(self):

        self.run_pipeline()

        self.generation.assert_called_once_with(
            query=self.query,
            context=self.context,
        )

    def test_18_nli_premise_hypothesis_order(self):

        claim_text = "PDF uploads are limited to 25 MB."

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(text=claim_text)
            )
        )

        self.run_pipeline()

        self.nli.assert_called_once_with()

        self.provider.predict.assert_called_once_with(
            premise=self.text,
            hypothesis=claim_text,
        )

    def test_19_no_retrieval_results(self):

        self.retrieval.return_value = []

        self.context_builder.return_value = (
            self.make_context()
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.generation.assert_not_called()

        self.nli.assert_not_called()

        self.assertEqual(
            response.timings.generation_ms,
            0.0,
        )

        self.assertEqual(
            response.timings.verification_ms,
            0.0,
        )

    def test_20_all_candidates_omitted(self):

        self.context_builder.return_value = (
            self.make_context(
                omitted_chunks=1
            )
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.retrieval.omitted_chunks,
            1,
        )

        self.assertEqual(
            response.retrieval.selected_evidence,
            0,
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.generation.assert_not_called()

        self.nli.assert_not_called()

    # =========================================
    # Answer outcomes: 8 tests
    # =========================================

    def test_21_fully_verified_answer(self):

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.status,
            "verified",
        )

        self.assertEqual(
            response.supported_count,
            1,
        )

        self.assertEqual(
            response.support_ratio,
            1.0,
        )

    def test_22_unsupported_answer(self):

        self.provider.predict.return_value = (
            self.make_prediction("unsupported")
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.supported_count,
            0,
        )

        self.assertEqual(
            response.rejected_count,
            1,
        )

    def test_23_contradicted_answer(self):

        self.provider.predict.return_value = (
            self.make_prediction("contradicted")
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer.rejected_claims[0].status,
            "contradicted",
        )

    def test_24_partially_verified_answer(self):

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(),
                self.make_claim(
                    text="Excel uploads are supported."
                ),
            )
        )

        self.provider.predict.side_effect = [
            self.make_prediction("supported"),
            self.make_prediction("unsupported"),
        ]

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.status,
            "partially_verified",
        )

        self.assertEqual(
            response.support_ratio,
            0.5,
        )

        self.assertEqual(
            response.rejected_count,
            1,
        )

    def test_25_conflicting_evidence(self):

        second = self.make_item(
            evidence_id="E2",
            chunk_id="synthetic_chunk_1",
            document_id=2,
            document_name="second.pdf",
            text="The maximum PDF size is 50 MB.",
        )

        self.retrieval.return_value = [
            Mock(), Mock()
        ]

        self.context_builder.return_value = (
            self.make_context(
                self.item,
                second,
            )
        )

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(
                    evidence_ids=["E1", "E2"]
                )
            )
        )

        self.provider.predict.side_effect = [
            self.make_prediction("supported"),
            self.make_prediction("contradicted"),
        ]

        response = self.run_pipeline()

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

    def test_26_generation_conflict_preserved(self):

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(),
                status="conflicting_evidence",
            )
        )

        response = self.run_pipeline()

        self.assertTrue(
            response.answer.source_conflict
        )

        self.assertEqual(
            response.answer.status,
            "conflicting_evidence",
        )

    def test_27_generation_abstention(self):

        self.generation.return_value = (
            self.make_answer(
                status="insufficient_evidence"
            )
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.answer.total_claims,
            0,
        )

        self.assertEqual(
            response.retrieval.selected_evidence,
            1,
        )

        self.assertEqual(
            response.timings.verification_ms,
            0.0,
        )

        self.generation.assert_called_once()

        self.nli.assert_not_called()

        self.provider.predict.assert_not_called()

    def test_28_multiple_supported_claims(self):

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(),
                self.make_claim(
                    text="The PDF limit is 25 MB."
                ),
            )
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.supported_count,
            2,
        )

        self.assertEqual(
            response.support_ratio,
            1.0,
        )

        self.assertEqual(
            self.provider.predict.call_count,
            2,
        )

    # =========================================
    # Failure handling: 7 tests
    # =========================================

    def test_29_retrieval_access_failure(self):

        self.retrieval.side_effect = (
            DocumentAccessError(
                "Document unavailable."
            )
        )

        with self.assertRaises(DocumentAccessError):

            self.run_pipeline(document_id=99)

        self.context_builder.assert_not_called()

        self.generation.assert_not_called()

        self.nli.assert_not_called()

    def test_30_context_access_failure(self):

        self.context_builder.side_effect = (
            DocumentAccessError(
                "Document unavailable."
            )
        )

        with self.assertRaises(DocumentAccessError):

            self.run_pipeline()

        self.generation.assert_not_called()

        self.nli.assert_not_called()

    def test_31_document_scope_mismatch(self):

        with self.assertRaisesRegex(
            RuntimeError,
            "Unexpected document",
        ):

            self.run_pipeline(document_id=2)

        self.generation.assert_not_called()

        self.nli.assert_not_called()

    def test_32_generation_failure(self):

        self.generation.side_effect = (
            RuntimeError("Synthetic LLM failure.")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Synthetic LLM failure",
        ):

            self.run_pipeline()

        self.nli.assert_not_called()

    def test_33_nli_provider_failure(self):

        self.nli.side_effect = (
            RuntimeError("Synthetic provider failure.")
        )

        with self.assertRaisesRegex(
            RuntimeError,
            "Synthetic provider failure",
        ):

            self.run_pipeline()

        self.provider.predict.assert_not_called()

    def test_34_nli_inference_failure(self):

        self.provider.predict.side_effect = (
            RuntimeError("Synthetic inference failure.")
        )

        with patch(
            MODULE + ".build_verified_answer"
        ) as filtering:

            with self.assertRaisesRegex(
                RuntimeError,
                "Synthetic inference failure",
            ):

                self.run_pipeline()

            filtering.assert_not_called()

    def test_35_fabricated_citation(self):

        self.generation.return_value = (
            self.make_answer(
                self.make_claim(
                    evidence_ids=["E99"]
                )
            )
        )

        with self.assertRaises(ValueError):

            self.run_pipeline()

        self.provider.predict.assert_not_called()

    # =========================================
    # Response integrity: 5 tests
    # =========================================

    def test_36_response_type_and_traceability(self):

        response = self.run_pipeline()

        self.assertIsInstance(
            response,
            VerifiedQAResponse,
        )

        evidence = response.evidence[0]

        self.assertEqual(
            evidence.evidence_id, "E1"
        )

        self.assertEqual(
            evidence.document_id, 1
        )

        self.assertEqual(
            evidence.document_name, "example.pdf"
        )

        self.assertEqual(
            evidence.page_number, 3
        )

        self.assertEqual(
            evidence.chunk_index, 0
        )

        self.assertEqual(
            evidence.text, self.text
        )

        self.assertEqual(
            evidence.reranker_score, 0.95
        )

    def test_37_retrieval_statistics(self):

        self.retrieval.return_value = [
            Mock(), Mock(), Mock()
        ]

        self.context_builder.return_value = (
            self.make_context(
                self.item,
                omitted_chunks=2,
            )
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.retrieval.retrieved_candidates,
            3,
        )

        self.assertEqual(
            response.retrieval.selected_evidence,
            1,
        )

        self.assertEqual(
            response.retrieval.omitted_chunks,
            2,
        )

        self.assertEqual(
            response.retrieval.total_characters,
            len(self.text),
        )

    def test_38_pipeline_timings(self):

        response = self.run_pipeline()

        timings = response.timings

        for value in (
            timings.retrieval_ms,
            timings.context_ms,
            timings.generation_ms,
            timings.verification_ms,
            timings.filtering_ms,
            timings.total_ms,
        ):

            self.assertGreaterEqual(
                value,
                0.0,
            )

        self.assertLessEqual(
            timings.component_total_ms,
            timings.total_ms + 0.001,
        )

    def test_39_no_internal_metadata_exposure(self):

        response = self.run_pipeline()

        evidence = response.model_dump()["evidence"][0]

        for field in (
            "filepath",
            "user_id",
            "sha256_hash",
            "ingestion_id",
            "chunk_id",
        ):

            self.assertNotIn(
                field,
                evidence,
            )

    def test_40_maximum_valid_query_length(self):

        query = "a" * 4000

        response = self.run_pipeline(
            query=query
        )

        self.assertEqual(
            response.question,
            query,
        )

        self.retrieval.assert_called_once()



    def make_conflict_test_context(self):

        second = self.make_item(
            evidence_id="E2",
            chunk_id="synthetic_chunk_1",
            document_id=2,
            document_name="second.pdf",
            text="The maximum PDF upload size is 50 MB.",
        )

        context = self.make_context(
            self.item,
            second,
        )

        self.retrieval.return_value = [
            Mock(),
            Mock(),
        ]

        self.context_builder.return_value = context

        return context

    def test_conflict_analysis_disabled_by_default(self):

        analyzer = self.start_patch(
            "analyze_conflicts"
        )

        response = self.run_pipeline()

        self.assertEqual(
            response.conflict_analysis.status,
            "not_run",
        )

        self.assertEqual(
            response.timings.conflict_analysis_ms,
            0.0,
        )

        analyzer.assert_not_called()

    def test_invalid_conflict_analysis_flag(self):

        analyzer = self.start_patch(
            "analyze_conflicts"
        )

        for value in ("true", 1, None, []):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    exception=TypeError,
                    enable_conflict_analysis=value,
                )

        analyzer.assert_not_called()

    def test_conflict_analysis_empty_context(self):

        self.retrieval.return_value = []

        self.context_builder.return_value = (
            self.make_context()
        )

        analyzer = self.start_patch(
            "analyze_conflicts",
            wraps=run_conflicts,
        )

        response = self.run_pipeline(
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "not_applicable",
        )

        analyzer.assert_called_once()

        self.generation.assert_not_called()
        self.nli.assert_not_called()

    def test_conflict_analysis_single_document(self):

        analyzer = self.start_patch(
            "analyze_conflicts",
            wraps=run_conflicts,
        )

        response = self.run_pipeline(
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "not_applicable",
        )

        analyzer.assert_called_once_with(
            self.context
        )

    def test_conflict_analysis_multiple_documents(self):

        context = self.make_conflict_test_context()

        conflict_provider = Mock()

        conflict_provider.predict.return_value = (
            self.make_prediction("supported")
        )

        analyzer = self.start_patch(
            "analyze_conflicts",
            side_effect=lambda evidence: run_conflicts(
                evidence,
                provider=conflict_provider,
            ),
        )

        response = self.run_pipeline(
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "completed",
        )

        self.assertEqual(
            response.conflict_analysis.statistics.evaluated_pairs,
            1,
        )

        self.assertEqual(
            response.timings.conflict_analysis_ms,
            response.conflict_analysis.elapsed_ms,
        )

        self.assertEqual(
            conflict_provider.predict.call_count,
            2,
        )

        analyzer.assert_called_once_with(context)

    def test_conflict_analysis_failure_preserves_answer(self):

        self.make_conflict_test_context()

        conflict_provider = Mock()

        conflict_provider.predict.side_effect = RuntimeError(
            "Conflict inference failed."
        )

        analyzer = self.start_patch(
            "analyze_conflicts",
            side_effect=lambda evidence: run_conflicts(
                evidence,
                provider=conflict_provider,
            ),
        )

        response = self.run_pipeline(
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "failed",
        )

        self.assertEqual(
            response.conflict_analysis.statistics.failed_pairs,
            1,
        )

        self.assertEqual(
            response.answer.status,
            "verified",
        )

        analyzer.assert_called_once()

    def test_conflict_analysis_respects_document_scope(self):

        self.make_conflict_test_context()

        analyzer = self.start_patch(
            "analyze_conflicts"
        )

        with self.assertRaises(RuntimeError):

            self.run_pipeline(
                document_id=1,
                enable_conflict_analysis=True,
            )

        analyzer.assert_not_called()
        self.generation.assert_not_called()

    def test_conflict_analysis_independent_of_generated_claims(self):

        self.make_conflict_test_context()

        self.generation.return_value = (
            self.make_answer(
                status="insufficient_evidence"
            )
        )

        conflict_provider = Mock()

        conflict_provider.predict.return_value = (
            self.make_prediction("supported")
        )

        analyzer = self.start_patch(
            "analyze_conflicts",
            side_effect=lambda evidence: run_conflicts(
                evidence,
                provider=conflict_provider,
            ),
        )

        response = self.run_pipeline(
            enable_conflict_analysis=True,
        )

        self.assertEqual(
            response.conflict_analysis.status,
            "completed",
        )

        analyzer.assert_called_once()

        self.nli.assert_not_called()
    def test_answer_mode_default_generative(self):

        with patch(
            f"{MODULE}.generate_extractive_answer"
        ) as extractive:

            response = self.run_pipeline()

        self.assertEqual(
            response.answer_mode,
            "generative",
        )

        self.assertEqual(
            response.model_dump()["answer_mode"],
            "generative",
        )

        extractive.assert_not_called()


    def test_answer_mode_explicit_generative(self):

        with patch(
            f"{MODULE}.generate_extractive_answer"
        ) as extractive:

            response = self.run_pipeline(
                answer_mode="generative"
            )

        self.assertEqual(
            response.answer_mode,
            "generative",
        )

        extractive.assert_not_called()


    def test_answer_mode_extractive_real_service(self):

        import numpy as np

        with (
            patch(
                f"{MODULE}.generate_structured_answer"
            ) as generative,

            patch(
                "app.services.extractive_answer_service."
                "score_sentences",
                return_value=np.array([5.0]),
            ) as scorer,
        ):

            response = self.run_pipeline(
                answer_mode="extractive"
            )

        generative.assert_not_called()

        scorer.assert_called_once()

        self.assertEqual(
            response.answer_mode,
            "extractive",
        )

        self.assertEqual(
            response.answer.status,
            "verified",
        )

        candidates = (
            scorer.call_args.kwargs["candidates"]
        )

        self.assertEqual(
            candidates[0].text,
            self.text,
        )

        self.assertEqual(
            candidates[0].evidence_ids,
            ("E1",),
        )


    def test_answer_mode_extractive_abstention(self):

        import numpy as np

        with (
            patch(
                f"{MODULE}.generate_structured_answer"
            ) as generative,

            patch(
                f"{MODULE}.get_nli_provider"
            ) as provider,

            patch(
                "app.services.extractive_answer_service."
                "score_sentences",
                return_value=np.array([-5.0]),
            ),
        ):

            response = self.run_pipeline(
                answer_mode="extractive"
            )

        self.assertEqual(
            response.answer_mode,
            "extractive",
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        generative.assert_not_called()

        provider.assert_not_called()


    def test_answer_mode_invalid_string(self):

        for value in (
            "",
            "unknown",
            "GENERATIVE",
            " extractive ",
        ):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    exception=ValueError,
                    answer_mode=value,
                )


    def test_answer_mode_invalid_type(self):

        for value in (
            None,
            True,
            1,
            [],
        ):

            with self.subTest(value=value):

                self.assert_invalid_input(
                    exception=TypeError,
                    answer_mode=value,
                )


    def test_answer_mode_extractive_empty_context(self):

        with (
            patch(
                f"{MODULE}.search_reranked_chunks",
                return_value=[],
            ),

            patch(
                f"{MODULE}.build_evidence_context",
                return_value=self.make_context(),
            ),

            patch(
                f"{MODULE}.generate_structured_answer"
            ) as generative,

            patch(
                f"{MODULE}.generate_extractive_answer"
            ) as extractive,

            patch(
                f"{MODULE}.get_nli_provider"
            ) as provider,
        ):

            response = self.run_pipeline(
                answer_mode="extractive"
            )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.answer_mode,
            "extractive",
        )

        generative.assert_not_called()

        extractive.assert_not_called()

        provider.assert_not_called()


    def test_answer_mode_extractive_no_silent_fallback(self):

        from app.services.extractive_answer_service import (
            ExtractiveAnswerError,
        )

        with (
            patch(
                f"{MODULE}.generate_structured_answer"
            ) as generative,

            patch(
                f"{MODULE}.generate_extractive_answer",
                side_effect=ExtractiveAnswerError(
                    "Local inference failed."
                ),
            ),
        ):

            with self.assertRaises(
                ExtractiveAnswerError
            ):

                self.run_pipeline(
                    answer_mode="extractive"
                )

        generative.assert_not_called()

if __name__ == "__main__":

    unittest.main()

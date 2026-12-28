import unittest

from unittest.mock import Mock, patch

from pydantic import ValidationError

from app.schemas.answer import AnswerClaim, GeneratedAnswer

from app.schemas.conflict import ConflictAnalysis

from app.schemas.verification import (
    NLIPrediction,
    ClaimVerification,
    EvidenceVerification,
)

from app.schemas.verified_answer import VerifiedAnswer

from app.schemas.verified_qa import (
    QAEvidence,
    RetrievalStatistics,
    PipelineTimings,
    SourceMatchedExcerpt,
    VerifiedQAResponse,
)

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.source_matched_excerpt_service import (
    build_source_matched_excerpts,
)

from app.services.verified_qa_service import answer_question


MODULE = "app.services.verified_qa_service"

CLAIM = "The maximum PDF upload size is 25 MB."


def make_context(*texts):

    items = tuple(
        EvidenceItem(
            evidence_id=f"E{i + 1}",
            chunk_id=f"chunk_{i}",
            document_id=1,
            document_name="example.pdf",
            page_number=1,
            chunk_index=i,
            text=text,
            reranker_score=0.95,
        )
        for i, text in enumerate(texts)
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
    text=CLAIM,
    status="unsupported",
    evidence_ids=("E1",),
    prediction=None,
):

    if prediction is None:

        probabilities = {
            "unsupported": (0.10, 0.10, 0.80),
            "contradicted": (0.05, 0.90, 0.05),
            "supported": (0.90, 0.05, 0.05),
        }

        entailment, contradiction, neutral = (
            probabilities[status]
        )

        prediction = NLIPrediction(
            entailment=entailment,
            contradiction=contradiction,
            neutral=neutral,
        )

    return ClaimVerification(
        claim=text,
        status=status,
        evidence_results=tuple(
            EvidenceVerification(
                evidence_id=evidence_id,
                prediction=prediction,
            )
            for evidence_id in evidence_ids
        ),
    )


def make_answer(*rejected):

    return VerifiedAnswer(
        status="insufficient_evidence",
        rejected_claims=tuple(rejected),
        total_claims=len(rejected),
    )


def make_response(
    answer,
    context,
    excerpts=(),
    mode="extractive",
):

    return VerifiedQAResponse(
        question="What is the PDF upload limit?",
        answer=answer,
        answer_mode=mode,
        source_matched_excerpts=excerpts,
        evidence=tuple(
            QAEvidence(
                evidence_id=item.evidence_id,
                document_id=item.document_id,
                document_name=item.document_name,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                text=item.text,
                reranker_score=item.reranker_score,
            )
            for item in context.items
        ),
        retrieval=RetrievalStatistics(
            retrieved_candidates=len(context.items),
            selected_evidence=len(context.items),
            omitted_chunks=0,
            total_characters=context.total_characters,
        ),
        timings=PipelineTimings(
            retrieval_ms=0.0,
            context_ms=0.0,
            generation_ms=0.0,
            verification_ms=0.0,
            filtering_ms=0.0,
            total_ms=0.0,
        ),
    )


class TestSourceMatchedExcerptService(unittest.TestCase):

    def build(self, answer, context, conflict=None):

        if conflict is None:
            conflict = ConflictAnalysis()

        return build_source_matched_excerpts(
            answer=answer,
            context=context,
            conflict_analysis=conflict,
        )

    def test_exact_source_match(self):

        context = make_context(CLAIM)

        answer = make_answer(make_claim())

        excerpts = self.build(answer, context)

        self.assertEqual(len(excerpts), 1)

        self.assertEqual(excerpts[0].text, CLAIM)

        self.assertEqual(
            excerpts[0].status,
            "source_matched_unverified",
        )

        self.assertEqual(excerpts[0].evidence_id, "E1")

        self.assertEqual(excerpts[0].start_char, 0)

        self.assertEqual(excerpts[0].end_char, len(CLAIM))

        self.assertEqual(
            answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(answer.supported_count, 0)

    def test_offsets_preserve_original_source(self):

        text = "Authentication is required. " + CLAIM

        context = make_context(text)

        excerpts = self.build(
            make_answer(make_claim()),
            context,
        )

        self.assertEqual(len(excerpts), 1)

        excerpt = excerpts[0]

        self.assertGreater(excerpt.start_char, 0)

        self.assertEqual(
            text[excerpt.start_char:excerpt.end_char],
            excerpt.text,
        )

    def test_modified_claim_rejected(self):

        result = self.build(
            make_answer(
                make_claim(
                    text=CLAIM.replace("25", "50")
                )
            ),
            make_context(CLAIM),
        )

        self.assertEqual(result, ())

    def test_partial_substring_rejected(self):

        result = self.build(
            make_answer(
                make_claim(text="25 MB.")
            ),
            make_context(CLAIM),
        )

        self.assertEqual(result, ())

    def test_repeated_sentence_rejected(self):

        result = self.build(
            make_answer(make_claim()),
            make_context(CLAIM + " " + CLAIM),
        )

        self.assertEqual(result, ())

    def test_contradicted_claim_rejected(self):

        result = self.build(
            make_answer(
                make_claim(status="contradicted")
            ),
            make_context(CLAIM),
        )

        self.assertEqual(result, ())

    def test_high_contradiction_guard(self):

        claim = make_claim(
            status="unsupported",
            prediction=NLIPrediction(
                entailment=0.05,
                contradiction=0.90,
                neutral=0.05,
            ),
        )

        result = self.build(
            make_answer(claim),
            make_context(CLAIM),
        )

        self.assertEqual(result, ())

    def test_supported_claim_not_repeated(self):

        answer = VerifiedAnswer(
            status="verified",
            supported_claims=(
                make_claim(status="supported"),
            ),
            total_claims=1,
        )

        result = self.build(
            answer,
            make_context(CLAIM),
        )

        self.assertEqual(result, ())

    def test_unknown_evidence_id_rejected(self):

        claim = make_claim(
            evidence_ids=("E9",),
        )

        with self.assertRaises(ValueError):

            self.build(
                make_answer(claim),
                make_context(CLAIM),
            )

    def test_uncited_source_not_used(self):

        result = self.build(
            make_answer(make_claim()),
            make_context(
                "Authentication is required.",
                CLAIM,
            ),
        )

        self.assertEqual(result, ())

    def test_one_excerpt_per_claim(self):

        claim = make_claim(
            evidence_ids=("E1", "E2"),
        )

        result = self.build(
            make_answer(claim),
            make_context(CLAIM, CLAIM),
        )

        self.assertEqual(len(result), 1)

        self.assertEqual(result[0].evidence_id, "E1")

    def test_multiple_claims_preserve_citations(self):

        second = "Authentication is required."

        result = self.build(
            make_answer(
                make_claim(),
                make_claim(
                    text=second,
                    evidence_ids=("E2",),
                ),
            ),
            make_context(CLAIM, second),
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            [item.evidence_id for item in result],
            ["E1", "E2"],
        )

    def test_known_conflict_suppresses_excerpt(self):

        # Isolate the conflict suppression branch.
        conflict = Mock(spec=ConflictAnalysis)

        conflict.findings = (
            Mock(decision="uncertain"),
        )

        result = self.build(
            make_answer(make_claim()),
            make_context(CLAIM),
            conflict=conflict,
        )

        self.assertEqual(result, ())

    def test_empty_evidence(self):

        result = self.build(
            make_answer(),
            make_context(),
        )

        self.assertEqual(result, ())


class TestSourceMatchedExcerptSchema(unittest.TestCase):

    def setUp(self):

        self.context = make_context(CLAIM)

        self.answer = make_answer(make_claim())

        self.excerpt = SourceMatchedExcerpt(
            evidence_id="E1",
            text=CLAIM,
            start_char=0,
            end_char=len(CLAIM),
        )

    def test_valid_response(self):

        response = make_response(
            self.answer,
            self.context,
            (self.excerpt,),
        )

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            len(response.source_matched_excerpts),
            1,
        )

    def test_default_backward_compatibility(self):

        response = make_response(
            self.answer,
            self.context,
        )

        self.assertEqual(
            response.source_matched_excerpts,
            (),
        )

    def test_generative_mode_rejected(self):

        with self.assertRaises(ValidationError):

            make_response(
                self.answer,
                self.context,
                (self.excerpt,),
                mode="generative",
            )

    def test_invalid_offset_length(self):

        with self.assertRaises(ValidationError):

            SourceMatchedExcerpt(
                evidence_id="E1",
                text=CLAIM,
                start_char=0,
                end_char=1,
            )

    def test_modified_source_text_rejected(self):

        modified = CLAIM.replace("25", "50")

        excerpt = SourceMatchedExcerpt(
            evidence_id="E1",
            text=modified,
            start_char=0,
            end_char=len(modified),
        )

        with self.assertRaises(ValidationError):

            make_response(
                self.answer,
                self.context,
                (excerpt,),
            )

    def test_duplicate_excerpts_rejected(self):

        with self.assertRaises(ValidationError):

            make_response(
                self.answer,
                self.context,
                (self.excerpt, self.excerpt),
            )


class TestSourceMatchedExcerptPipeline(unittest.TestCase):

    def run_pipeline(self, mode):

        context = make_context(CLAIM)

        generated = GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    claim=CLAIM,
                    evidence_ids=["E1"],
                )
            ],
        )

        provider = Mock()

        provider.predict.return_value = NLIPrediction(
            entailment=0.10,
            contradiction=0.10,
            neutral=0.80,
        )

        with (
            patch(
                f"{MODULE}.search_reranked_chunks",
                return_value=[Mock()],
            ),
            patch(
                f"{MODULE}.build_evidence_context",
                return_value=context,
            ),
            patch(
                f"{MODULE}.generate_extractive_answer",
                return_value=generated,
            ),
            patch(
                f"{MODULE}.generate_structured_answer",
                return_value=generated,
            ),
            patch(
                f"{MODULE}.get_nli_provider",
                return_value=provider,
            ),
        ):

            response = answer_question(
                db=Mock(),
                query="What is the PDF upload limit?",
                user_id=1,
                answer_mode=mode,
            )

        return response

    def test_extractive_uncertain_response(self):

        response = self.run_pipeline("extractive")

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(response.answer.supported_count, 0)

        self.assertEqual(
            len(response.source_matched_excerpts),
            1,
        )

        self.assertEqual(
            response.source_matched_excerpts[0].text,
            CLAIM,
        )

    def test_generative_mode_no_fallback(self):

        response = self.run_pipeline("generative")

        self.assertEqual(
            response.answer.status,
            "insufficient_evidence",
        )

        self.assertEqual(
            response.source_matched_excerpts,
            (),
        )


if __name__ == "__main__":
    unittest.main()

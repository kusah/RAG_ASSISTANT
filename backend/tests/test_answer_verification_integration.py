
import time
import unittest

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

from app.services.claim_verification_service import (
    verify_claims,
)

from app.services.answer_verification_service import (
    build_verified_answer,
)


class TestAnswerVerificationIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        previous_threads = torch.get_num_threads()

        cls.addClassCleanup(
            torch.set_num_threads,
            previous_threads,
        )

        torch.set_num_threads(2)

        cls.provider = get_nli_provider()

        # Warm up the actual neural network

        cls.provider.predict(
            premise="The maximum upload size is 25 MB.",
            hypothesis="The maximum upload size is 25 MB.",
        )

    def make_context(self, *texts):

        items = tuple(
            EvidenceItem(
                evidence_id=f"E{i}",
                chunk_id=f"integration_chunk_{i}",
                document_id=i,
                document_name=f"document_{i}.pdf",
                page_number=1,
                chunk_index=0,
                text=text,
                reranker_score=0.95,
            )
            for i, text in enumerate(texts, start=1)
        )

        return EvidenceContext(
            items=items,
            total_characters=sum(
                len(item.text)
                for item in items
            ),
            omitted_chunks=0,
        )

    def make_claim(self, text, *evidence_ids):

        return AnswerClaim(
            claim=text,
            evidence_ids=list(evidence_ids),
        )

    def evaluate(
        self,
        context,
        *claims,
        status="answered",
    ):

        answer = GeneratedAnswer(
            status=status,
            claims=list(claims),
        )

        start = time.perf_counter()

        verifications = verify_claims(
            answer=answer,
            context=context,
            provider=self.provider,
            entailment_threshold=0.80,
            contradiction_threshold=0.80,
        )

        result = build_verified_answer(
            answer=answer,
            verifications=verifications,
        )

        elapsed_ms = (
            time.perf_counter() - start
        ) * 1000

        print(
            f"\nFinal status: {result.status}"
        )

        print(
            f"Supported: {result.supported_count} | "
            f"Rejected: {result.rejected_count} | "
            f"Conflicting: {result.conflicting_count}"
        )

        print(
            f"Support ratio: {result.support_ratio:.2%}"
        )

        for verification in verifications:

            print(
                f"Claim: {verification.claim}"
            )

            print(
                f"Classification: {verification.status}"
            )

            for evidence in verification.evidence_results:

                print(
                    evidence.evidence_id,
                    evidence.prediction.model_dump(),
                )

        print(
            f"Verification and filtering time: "
            f"{elapsed_ms:.2f} ms"
        )

        return result

    # =====================================
    # 1. Fully supported answer
    # =====================================

    def test_fully_verified_answer(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB."
        )

        claim = self.make_claim(
            "The maximum PDF upload size is 25 MB.",
            "E1",
        )

        result = self.evaluate(context, claim)

        self.assertEqual(result.status, "verified")
        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.rejected_count, 0)
        self.assertEqual(result.support_ratio, 1.0)

    # =====================================
    # 2. Numerical contradiction
    # =====================================

    def test_numerical_hallucination_rejected(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB."
        )

        claim = self.make_claim(
            "The maximum PDF upload size is 50 MB.",
            "E1",
        )

        result = self.evaluate(context, claim)

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.supported_count, 0)
        self.assertEqual(result.rejected_count, 1)

        self.assertEqual(
            result.rejected_claims[0].status,
            "contradicted",
        )

    # =====================================
    # 3. Unsupported information
    # =====================================

    def test_unsupported_claim_rejected(self):

        context = self.make_context(
            "Users must authenticate before uploading documents."
        )

        claim = self.make_claim(
            "The system supports Excel files.",
            "E1",
        )

        result = self.evaluate(context, claim)

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.supported_count, 0)

        self.assertEqual(
            result.rejected_claims[0].status,
            "unsupported",
        )

    # =====================================
    # 4. Negation contradiction
    # =====================================

    def test_negation_rejected(self):

        context = self.make_context(
            "All stored documents are encrypted."
        )

        claim = self.make_claim(
            "Stored documents are not encrypted.",
            "E1",
        )

        result = self.evaluate(context, claim)

        self.assertEqual(result.supported_count, 0)

        self.assertEqual(
            result.rejected_claims[0].status,
            "contradicted",
        )

    # =====================================
    # 5. Mixed answer filtering
    # =====================================

    def test_mixed_answer_filtering(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "Users must authenticate before uploading documents.",
        )

        supported = self.make_claim(
            "The maximum PDF upload size is 25 MB.",
            "E1",
        )

        contradicted = self.make_claim(
            "The maximum PDF upload size is 50 MB.",
            "E1",
        )

        unsupported = self.make_claim(
            "The system supports Excel files.",
            "E2",
        )

        result = self.evaluate(
            context,
            supported,
            contradicted,
            unsupported,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.total_claims, 3)
        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.rejected_count, 2)

        self.assertAlmostEqual(
            result.support_ratio,
            1 / 3,
        )

        self.assertEqual(
            result.supported_claims[0].claim,
            supported.claim,
        )

    # =====================================
    # 6. Conflicting evidence
    # =====================================

    def test_conflicting_evidence(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 50 MB.",
        )

        claim = self.make_claim(
            "The maximum PDF upload size is 25 MB.",
            "E1",
            "E2",
        )

        result = self.evaluate(context, claim)

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertEqual(result.supported_count, 0)
        self.assertEqual(result.conflicting_count, 1)

        self.assertFalse(result.source_conflict)

    # =====================================
    # 7. Supported claim plus conflict
    # =====================================

    def test_supported_and_conflicting_claims(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 50 MB.",
            "Authentication is required.",
        )

        supported = self.make_claim(
            "Authentication is required.",
            "E3",
        )

        conflicting = self.make_claim(
            "The maximum PDF upload size is 25 MB.",
            "E1",
            "E2",
        )

        result = self.evaluate(
            context,
            supported,
            conflicting,
        )

        self.assertEqual(
            result.status,
            "partially_verified",
        )

        self.assertEqual(result.supported_count, 1)
        self.assertEqual(result.conflicting_count, 1)
        self.assertEqual(result.support_ratio, 0.5)

    # =====================================
    # 8. Preserve generation conflict
    # =====================================

    def test_generated_conflict_preserved(self):

        context = self.make_context(
            "Document A states that the upload limit is 25 MB.",
            "Document B states that the upload limit is 50 MB.",
        )

        first = self.make_claim(
            "Document A states that the upload limit is 25 MB.",
            "E1",
        )

        second = self.make_claim(
            "Document B states that the upload limit is 50 MB.",
            "E2",
        )

        result = self.evaluate(
            context,
            first,
            second,
            status="conflicting_evidence",
        )

        self.assertEqual(
            result.status,
            "conflicting_evidence",
        )

        self.assertTrue(result.source_conflict)
        self.assertEqual(result.supported_count, 2)
        self.assertEqual(result.support_ratio, 1.0)

    # =====================================
    # 9. Abstention
    # =====================================

    def test_abstention_preserved(self):

        context = self.make_context()

        result = self.evaluate(
            context,
            status="insufficient_evidence",
        )

        self.assertEqual(
            result.status,
            "insufficient_evidence",
        )

        self.assertEqual(result.total_claims, 0)
        self.assertEqual(result.support_ratio, 0.0)

    # =====================================
    # 10. Evidence traceability
    # =====================================

    def test_evidence_traceability(self):

        context = self.make_context(
            "Authentication is required."
        )

        claim = self.make_claim(
            "Authentication is required.",
            "E1",
        )

        result = self.evaluate(context, claim)

        verification = result.supported_claims[0]

        self.assertEqual(
            verification.claim,
            claim.claim,
        )

        self.assertEqual(
            verification.evidence_results[0].evidence_id,
            "E1",
        )

        prediction = (
            verification.evidence_results[0].prediction
        )

        self.assertAlmostEqual(
            prediction.entailment
            + prediction.contradiction
            + prediction.neutral,
            1.0,
            places=5,
        )

    # =====================================
    # 11. Fabricated citation rejection
    # =====================================

    def test_fabricated_citation_rejected(self):

        context = self.make_context(
            "Authentication is required."
        )

        claim = self.make_claim(
            "Authentication is required.",
            "E99",
        )

        with self.assertRaises(ValueError):

            self.evaluate(context, claim)

    # =====================================
    # 12. Oversized NLI input fails closed
    # =====================================

    def test_oversized_evidence_fails_closed(self):

        context = self.make_context(
            "authentication " * 600
        )

        claim = self.make_claim(
            "Authentication is required.",
            "E1",
        )

        with self.assertRaises(NLIInputError):

            self.evaluate(context, claim)


if __name__ == "__main__":
    unittest.main()

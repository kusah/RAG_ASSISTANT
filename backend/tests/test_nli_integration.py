
import unittest
import time

import torch

from app.schemas.answer import (
    AnswerClaim,
    GeneratedAnswer,
)

from app.services.evidence_context_service import (
    EvidenceItem,
    EvidenceContext,
)

from app.services.claim_verification_service import (
    verify_claims,
)

from app.services.nli_provider import (
    get_nli_provider,
)


class TestNLIIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.previous_threads = torch.get_num_threads()

        cls.addClassCleanup(
            torch.set_num_threads,
            cls.previous_threads,
        )

        torch.set_num_threads(2)

        cls.provider = get_nli_provider()

        print("\nInitializing real NLI model...")

        start = time.perf_counter()

        cls.provider.predict(
            premise="The system accepts PDF files.",
            hypothesis="The system accepts PDF files.",
        )

        elapsed = time.perf_counter() - start

        print(
            f"NLI initialization: {elapsed:.3f}s"
        )

    def make_context(self, *texts):

        items = tuple(
            EvidenceItem(
                evidence_id=f"E{i}",
                chunk_id=f"chunk_{i}",
                document_id=i,
                document_name=f"document_{i}.pdf",
                page_number=1,
                chunk_index=0,
                text=text,
                reranker_score=0.95,
            )
            for i, text in enumerate(
                texts,
                start=1,
            )
        )

        return EvidenceContext(
            items=items,
            total_characters=sum(
                len(text) for text in texts
            ),
            omitted_chunks=0,
        )

    def make_answer(self, claim, evidence_ids):

        return GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    claim=claim,
                    evidence_ids=evidence_ids,
                )
            ],
        )

    def verify(self, answer, context):

        start = time.perf_counter()

        results = verify_claims(
            answer=answer,
            context=context,
            provider=self.provider,
            entailment_threshold=0.80,
            contradiction_threshold=0.80,
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        for result in results:

            print(
                f"\nClaim: {result.claim}"
            )

            print(
                f"Status: {result.status}"
            )

            for evidence in result.evidence_results:

                print(
                    evidence.evidence_id,
                    evidence.prediction.model_dump(),
                )

        print(
            f"Verification time: {elapsed:.2f} ms"
        )

        return results

    # 1. Identical factual claim

    def test_identical_claim(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB."
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 25 MB.",
            ["E1"],
        )

        results = self.verify(answer, context)

        self.assertEqual(len(results), 1)

        self.assertEqual(
            results[0].status,
            "supported",
        )

    # 2. Paraphrased claim

    def test_paraphrased_claim(self):

        context = self.make_context(
            "The system accepts PDF documents."
        )

        answer = self.make_answer(
            "PDF documents can be uploaded.",
            ["E1"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "supported",
        )

    # 3. Incorrect numerical claim

    def test_numerical_contradiction(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB."
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 50 MB.",
            ["E1"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "contradicted",
        )

    # 4. Explicit negation

    def test_negation(self):

        context = self.make_context(
            "All uploaded documents are encrypted."
        )

        answer = self.make_answer(
            "Uploaded documents are not encrypted.",
            ["E1"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "contradicted",
        )

    # 5. Unsupported claim

    def test_unsupported_claim(self):

        context = self.make_context(
            "Users must authenticate before uploading files."
        )

        answer = self.make_answer(
            "The system supports Excel files.",
            ["E1"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "unsupported",
        )

    # 6. Conflicting evidence

    def test_conflicting_evidence(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 50 MB.",
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 25 MB.",
            ["E1", "E2"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "conflicting",
        )

    # 7. Support plus unrelated evidence

    def test_support_with_neutral_evidence(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "Users must authenticate before uploading files.",
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 25 MB.",
            ["E1", "E2"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "supported",
        )

    # 8. Contradiction plus unrelated evidence

    def test_contradiction_with_neutral_evidence(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "Users must authenticate before uploading files.",
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 50 MB.",
            ["E1", "E2"],
        )

        results = self.verify(answer, context)

        self.assertEqual(
            results[0].status,
            "contradicted",
        )

    # 9. Independent verification of claims

    def test_multiple_claims(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "Users must authenticate before uploading files.",
        )

        answer = GeneratedAnswer(
            status="answered",
            claims=[
                AnswerClaim(
                    claim=(
                        "The maximum PDF upload "
                        "size is 25 MB."
                    ),
                    evidence_ids=["E1"],
                ),
                AnswerClaim(
                    claim=(
                        "The maximum PDF upload "
                        "size is 50 MB."
                    ),
                    evidence_ids=["E1"],
                ),
                AnswerClaim(
                    claim="The system supports Excel files.",
                    evidence_ids=["E2"],
                ),
            ],
        )

        results = self.verify(answer, context)

        self.assertEqual(len(results), 3)

        self.assertEqual(
            [result.status for result in results],
            [
                "supported",
                "contradicted",
                "unsupported",
            ],
        )

    # 10. Fabricated citation

    def test_fabricated_citation(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB."
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 25 MB.",
            ["E99"],
        )

        with self.assertRaises(ValueError):

            self.verify(answer, context)

    # 11. Insufficient evidence abstention

    def test_abstention(self):

        context = self.make_context()

        answer = GeneratedAnswer(
            status="insufficient_evidence",
            claims=[],
        )

        results = self.verify(answer, context)

        self.assertEqual(results, ())

    # 12. Evidence traceability

    def test_evidence_traceability(self):

        context = self.make_context(
            "The maximum PDF upload size is 25 MB.",
            "The maximum PDF upload size is 50 MB.",
        )

        answer = self.make_answer(
            "The maximum PDF upload size is 25 MB.",
            ["E1", "E2"],
        )

        results = self.verify(answer, context)

        evidence_results = (
            results[0].evidence_results
        )

        self.assertEqual(
            len(evidence_results),
            2,
        )

        self.assertEqual(
            [
                evidence.evidence_id
                for evidence in evidence_results
            ],
            ["E1", "E2"],
        )

        for evidence in evidence_results:

            prediction = evidence.prediction

            self.assertAlmostEqual(
                prediction.entailment
                + prediction.contradiction
                + prediction.neutral,
                1.0,
                places=5,
            )


if __name__ == "__main__":
    unittest.main()

import unittest

from app.schemas.conflict import (
    MAX_SOURCE_CLAIMS,
    MAX_CLAIM_LENGTH,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)

from app.services.source_claim_extraction_service import (
    extract_source_claims,
    get_sentencizer,
)


def make_evidence(
    text,
    evidence_id="E1",
    document_id=1,
):

    return EvidenceItem(
        evidence_id=evidence_id,
        chunk_id=f"chunk_{evidence_id}",
        document_id=document_id,
        document_name=f"document_{document_id}.pdf",
        page_number=1,
        chunk_index=0,
        text=text,
        reranker_score=1.0,
    )


def make_context(*items):

    return EvidenceContext(
        items=tuple(items),
        total_characters=sum(
            len(item.text) for item in items
        ),
        omitted_chunks=0,
    )


class TestSourceClaimExtraction(unittest.TestCase):

    def extract(self, text):

        return extract_source_claims(
            make_context(make_evidence(text))
        )

    def test_empty_context(self):

        result = extract_source_claims(make_context())

        self.assertEqual(result.claims, ())
        self.assertEqual(result.omitted_claims, 0)

    def test_normal_sentences(self):

        result = self.extract(
            "The limit is 25 MB. Authentication is required."
        )

        self.assertEqual(
            [claim.text for claim in result.claims],
            [
                "The limit is 25 MB.",
                "Authentication is required.",
            ],
        )

    def test_abbreviations(self):

        result = self.extract(
            "Dr. Sharma approved the policy. "
            "The policy is active."
        )

        self.assertEqual(len(result.claims), 2)

        self.assertEqual(
            result.claims[0].text,
            "Dr. Sharma approved the policy.",
        )

    def test_decimal_values(self):

        result = self.extract(
            "The threshold is 0.80. The rate is 0.001."
        )

        self.assertEqual(len(result.claims), 2)

    def test_lowercase_sentence_start(self):

        result = self.extract(
            "The service supports PDFs. "
            "iOS devices are supported."
        )

        self.assertEqual(len(result.claims), 2)

    def test_explicit_bullet_boundaries(self):

        result = self.extract(
            "- Maximum size: 25 MB\n"
            "- Authentication: required\n"
            "- Token expiry: 30 minutes"
        )

        self.assertEqual(
            [claim.text for claim in result.claims],
            [
                "- Maximum size: 25 MB",
                "- Authentication: required",
                "- Token expiry: 30 minutes",
            ],
        )

    def test_wrapped_sentence_not_split(self):

        result = self.extract(
            "The maximum upload\nsize is 25 MB."
        )

        self.assertEqual(len(result.claims), 1)

    def test_exact_unicode_offsets(self):

        text = "  Résumé — café.  The limit is 25 MB.  "

        result = self.extract(text)

        for claim in result.claims:

            self.assertEqual(
                text[claim.start_char:claim.end_char],
                claim.text,
            )

    def test_negation_preserved(self):

        text = "Authentication is not required."

        result = self.extract(text)

        self.assertEqual(result.claims[0].text, text)

    def test_qualification_preserved(self):

        text = "Some users may upload documents."

        result = self.extract(text)

        self.assertEqual(result.claims[0].text, text)

    def test_compound_sentence_preserved(self):

        text = (
            "The limit is 25 MB, but administrators "
            "may upload 50 MB."
        )

        result = self.extract(text)

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.claims[0].text, text)

    def test_question_omitted(self):

        result = self.extract(
            "Is authentication required? "
            "Authentication is mandatory."
        )

        self.assertEqual(len(result.claims), 1)
        self.assertEqual(result.omitted_claims, 1)

        self.assertEqual(
            result.claims[0].text,
            "Authentication is mandatory.",
        )

    def test_overlong_claim_omitted(self):

        result = self.extract(
            "word " * MAX_CLAIM_LENGTH + "."
        )

        self.assertEqual(len(result.claims), 0)
        self.assertGreaterEqual(result.omitted_claims, 1)

    def test_cross_document_duplicates_preserved(self):

        text = "The maximum upload size is 25 MB."

        result = extract_source_claims(
            make_context(
                make_evidence(text, "E1", 1),
                make_evidence(text, "E2", 2),
            )
        )

        self.assertEqual(len(result.claims), 2)

        self.assertEqual(
            {claim.document_id for claim in result.claims},
            {1, 2},
        )

    def test_round_robin_and_claim_limit(self):

        text = " ".join(
            f"The record number is {i}."
            for i in range(MAX_SOURCE_CLAIMS + 1)
        )

        result = extract_source_claims(
            make_context(
                make_evidence(text, "E1", 1),
                make_evidence(
                    "The service is available.",
                    "E2",
                    2,
                ),
            )
        )

        self.assertEqual(
            len(result.claims),
            MAX_SOURCE_CLAIMS,
        )

        self.assertEqual(
            result.claims[1].document_id,
            2,
        )

        self.assertEqual(result.omitted_claims, 2)

    def test_deterministic_selection(self):

        context = make_context(
            make_evidence("The policy is active."),
            make_evidence(
                "The policy is inactive.",
                "E2",
                2,
            ),
        )

        self.assertEqual(
            extract_source_claims(context),
            extract_source_claims(context),
        )

    def test_duplicate_evidence_id_rejected(self):

        context = make_context(
            make_evidence("The policy is active."),
            make_evidence("The policy is inactive."),
        )

        with self.assertRaises(ValueError):
            extract_source_claims(context)

    def test_character_count_mismatch_rejected(self):

        context = EvidenceContext(
            items=(make_evidence("The policy is active."),),
            total_characters=1,
            omitted_chunks=0,
        )

        with self.assertRaises(ValueError):
            extract_source_claims(context)

    def test_invalid_context(self):

        with self.assertRaises(TypeError):
            extract_source_claims(None)

    def test_sentencizer_cached(self):

        self.assertIs(
            get_sentencizer(),
            get_sentencizer(),
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)

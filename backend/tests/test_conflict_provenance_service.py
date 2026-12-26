import unittest

from pydantic import ValidationError

from app.schemas.conflict import SourceClaim

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)

from app.services.conflict_provenance_service import (
    ConflictProvenanceError,
    validate_source_claims,
)


class TestConflictProvenanceService(unittest.TestCase):

    def setUp(self):

        self.text = (
            "PDF uploads are limited to 25 MB. "
            "Authentication is required."
        )

        self.first = self.make_evidence(
            "E1", 1, self.text
        )

        self.second = self.make_evidence(
            "E2", 2,
            "PDF uploads are limited to 50 MB."
        )

        self.context = self.make_context(
            self.first,
            self.second,
        )

        self.claim = self.make_claim(
            "C1", self.first,
            "PDF uploads are limited to 25 MB."
        )

    def make_evidence(
        self, evidence_id, document_id, text
    ):

        return EvidenceItem(
            evidence_id=evidence_id,
            chunk_id=f"synthetic_{evidence_id}",
            document_id=document_id,
            document_name=f"document_{document_id}.pdf",
            page_number=1,
            chunk_index=0,
            text=text,
            reranker_score=0.95,
        )

    def make_context(self, *items):

        return EvidenceContext(
            items=tuple(items),
            total_characters=sum(
                len(item.text) for item in items
            ),
            omitted_chunks=0,
        )

    def make_claim(
        self, claim_id, evidence, text, **overrides
    ):

        start = evidence.text.index(text)

        data = {
            "claim_id": claim_id,
            "evidence_id": evidence.evidence_id,
            "document_id": evidence.document_id,
            "text": text,
            "start_char": start,
            "end_char": start + len(text),
        }

        data.update(overrides)

        return SourceClaim(**data)

    def test_01_valid_source_claim(self):

        result = validate_source_claims(
            (self.claim,), self.context
        )

        self.assertEqual(
            result, {"C1": self.first}
        )

    def test_02_multiple_documents(self):

        second_claim = self.make_claim(
            "C2", self.second, self.second.text
        )

        result = validate_source_claims(
            (self.claim, second_claim),
            self.context,
        )

        self.assertEqual(
            result,
            {
                "C1": self.first,
                "C2": self.second,
            },
        )

    def test_03_multiple_claims_same_evidence(self):

        second_claim = self.make_claim(
            "C2", self.first,
            "Authentication is required."
        )

        result = validate_source_claims(
            (self.claim, second_claim),
            self.context,
        )

        self.assertEqual(len(result), 2)

        self.assertEqual(
            result["C2"], self.first
        )

    def test_04_empty_claims(self):

        self.assertEqual(
            validate_source_claims(
                (), self.context
            ),
            {},
        )

    def test_05_invalid_claim_collection(self):

        for value in (None, [], {}, "claim"):

            with self.subTest(value=value):

                with self.assertRaises(TypeError):
                    validate_source_claims(
                        value, self.context
                    )

    def test_06_invalid_context(self):

        with self.assertRaises(TypeError):
            validate_source_claims(
                (self.claim,), None
            )

    def test_07_invalid_claim_type(self):

        with self.assertRaises(TypeError):
            validate_source_claims(
                ("invalid",), self.context
            )

    def test_08_unknown_evidence(self):

        claim = self.claim.model_copy(
            update={"evidence_id": "E99"}
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "unavailable evidence",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_09_document_mismatch(self):

        claim = self.claim.model_copy(
            update={"document_id": 2}
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "document mismatch",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_10_modified_numeric_value(self):

        claim = self.claim.model_copy(
            update={
                "text": self.claim.text.replace(
                    "25 MB", "50 MB"
                )
            }
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "text does not match",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_11_case_modification(self):

        claim = self.claim.model_copy(
            update={"text": self.claim.text.lower()}
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "text does not match",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_12_whitespace_modification(self):

        claim = self.claim.model_copy(
            update={
                "text": self.claim.text.replace(
                    " ", "\t", 1
                )
            }
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "text does not match",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_13_shifted_offsets(self):

        claim = self.claim.model_copy(
            update={
                "start_char": 1,
                "end_char": self.claim.end_char + 1,
            }
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "text does not match",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_14_out_of_bounds_offsets(self):

        start = len(self.first.text)

        claim = self.claim.model_copy(
            update={
                "start_char": start,
                "end_char": start + len(self.claim.text),
            }
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "exceed evidence bounds",
        ):
            validate_source_claims(
                (claim,), self.context
            )

    def test_15_duplicate_claim_id(self):

        second_claim = self.make_claim(
            "C1", self.second, self.second.text
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "Duplicate source claim ID",
        ):
            validate_source_claims(
                (self.claim, second_claim),
                self.context,
            )

    def test_16_duplicate_source_span(self):

        duplicate = self.claim.model_copy(
            update={"claim_id": "C2"}
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "Duplicate source claim span",
        ):
            validate_source_claims(
                (self.claim, duplicate),
                self.context,
            )

    def test_17_duplicate_evidence_ids(self):

        context = self.make_context(
            self.first, self.first
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "Duplicate evidence IDs",
        ):
            validate_source_claims(
                (self.claim,), context
            )

    def test_18_unicode_character_offsets(self):

        evidence = self.make_evidence(
            "E3", 3, "Résumé — café. Value: 25 MB."
        )

        claim = self.make_claim(
            "C3", evidence, "Value: 25 MB."
        )

        result = validate_source_claims(
            (claim,), self.make_context(evidence)
        )

        self.assertEqual(
            result["C3"], evidence
        )

    def test_19_source_claim_limit(self):

        claims = tuple(
            self.claim.model_copy(
                update={"claim_id": f"C{i}"}
            )
            for i in range(1, 42)
        )

        with self.assertRaisesRegex(
            ConflictProvenanceError,
            "Source claim limit exceeded",
        ):
            validate_source_claims(
                claims, self.context
            )

    def test_20_schema_boundary_revalidation(self):

        invalid = self.claim.model_copy(
            update={"document_id": -1}
        )

        with self.assertRaises(ValidationError):
            validate_source_claims(
                (invalid,), self.context
            )


if __name__ == "__main__":
    unittest.main()

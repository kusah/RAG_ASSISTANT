import unittest

from app.services.extractive_answer_service import (
    split_sentences,
    collect_sentence_candidates,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)


class TestExtractiveAnswerService(unittest.TestCase):

    @staticmethod
    def make_context(*texts):

        items = tuple(

            EvidenceItem(
                evidence_id=f"E{index}",
                chunk_id=f"test_chunk_{index}",
                document_id=index,
                document_name=f"document_{index}.pdf",
                page_number=1,
                chunk_index=0,
                text=text,
                reranker_score=0.95,
            )

            for index, text in enumerate(
                texts, start=1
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

    def test_normal_sentences(self):

        text = (
            "Authentication is required. "
            "Logging is enabled."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "Authentication is required.",
                "Logging is enabled.",
            ],
        )

    def test_bullet_point_separation(self):

        text = (
            "Overview of Glycolysis:\n"
            "• Glucose is oxidized into pyruvate.\n"
            "• NAD+ is reduced to NADH.\n"
            "• ADP is phosphorylated into ATP."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "Glucose is oxidized into pyruvate.",
                "NAD+ is reduced to NADH.",
                "ADP is phosphorylated into ATP.",
            ],
        )

    def test_numbered_list_separation(self):

        text = (
            "4. tblastn compares protein sequences.\n"
            "5. tblastx compares translated sequences."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "tblastn compares protein sequences.",
                "tblastx compares translated sequences.",
            ],
        )

    def test_wrapped_numbered_list(self):

        first = (
            "tblastn compares proteins against\n"
            "\n   translated nucleotide databases"
        )

        second = (
            "tblastx compares translated sequences."
        )

        text = f"4. {first}\n\n5. {second}"

        self.assertEqual(
            split_sentences(text),
            [first, second],
        )

    def test_abbreviations(self):

        text = (
            "Dr. Sharma approved the policy. "
            "The U.S. office uses version 2.0."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "Dr. Sharma approved the policy.",
                "The U.S. office uses version 2.0.",
            ],
        )

    def test_lowercase_sentence_start(self):

        text = (
            "The service supports PDFs. "
            "iOS devices are supported."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "The service supports PDFs.",
                "iOS devices are supported.",
            ],
        )

    def test_numeric_values_preserved(self):

        text = (
            "The threshold is 0.80. "
            "The learning rate is 0.001."
        )

        self.assertEqual(
            split_sentences(text),
            [
                "The threshold is 0.80.",
                "The learning rate is 0.001.",
            ],
        )

    def test_questions_and_headings_excluded(self):

        text = (
            "Overview:\n"
            "• What is authentication?\n"
            "• Authentication is mandatory."
        )

        self.assertEqual(
            split_sentences(text),
            ["Authentication is mandatory."],
        )

    def test_candidate_source_preservation(self):

        context = self.make_context(
            "• Authentication is mandatory.\n"
            "• Audit logging is enabled."
        )

        candidates = collect_sentence_candidates(
            context
        )

        self.assertEqual(
            len(candidates), 2
        )

        for candidate in candidates:

            self.assertIn(
                candidate.text,
                context.items[0].text,
            )

            self.assertEqual(
                candidate.evidence_ids,
                ("E1",),
            )

    def test_duplicate_candidate_citations(self):

        context = self.make_context(
            "• Authentication is mandatory.",
            "1. Authentication is mandatory.",
        )

        candidates = collect_sentence_candidates(
            context
        )

        self.assertEqual(
            len(candidates), 1
        )

        self.assertEqual(
            candidates[0].text,
            "Authentication is mandatory.",
        )

        self.assertEqual(
            candidates[0].evidence_ids,
            ("E1", "E2"),
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)
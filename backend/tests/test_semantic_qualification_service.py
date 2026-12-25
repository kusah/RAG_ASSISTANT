import unittest

from dataclasses import FrozenInstanceError

from evaluation.offline_qa.semantic_qualification_service import (
    detect_semantic_qualification,
)


class TestSemanticQualification(unittest.TestCase):

    def assert_qualification(self, claim, category, term):
        result = detect_semantic_qualification(claim)

        self.assertTrue(result.is_qualified)
        self.assertIn(category, result.categories)
        self.assertIn(term, result.matched_terms)
        self.assertEqual(result.original_claim, claim)

    def test_existential_some(self):
        self.assert_qualification(
            "Some JWT tokens expire after 30 minutes.",
            "existential",
            "some",
        )

    def test_existential_several(self):
        self.assert_qualification(
            "Several servers have 8 GB of RAM.",
            "existential",
            "several",
        )

    def test_existential_many(self):
        self.assert_qualification(
            "Many users can upload documents.",
            "existential",
            "many",
        )

    def test_existential_few(self):
        self.assert_qualification(
            "Few requests are cached.",
            "existential",
            "few",
        )

    def test_existential_certain(self):
        self.assert_qualification(
            "Certain documents are encrypted.",
            "existential",
            "certain",
        )

    def test_frequency_usually(self):
        self.assert_qualification(
            "JWT tokens usually expire after 30 minutes.",
            "frequency",
            "usually",
        )

    def test_frequency_sometimes(self):
        self.assert_qualification(
            "Requests sometimes fail.",
            "frequency",
            "sometimes",
        )

    def test_frequency_often(self):
        self.assert_qualification(
            "The application often caches requests.",
            "frequency",
            "often",
        )

    def test_frequency_typically(self):
        self.assert_qualification(
            "Backups are typically retained for 30 days.",
            "frequency",
            "typically",
        )

    def test_approximation_approximately(self):
        self.assert_qualification(
            "Tokens expire after approximately 30 minutes.",
            "approximation",
            "approximately",
        )

    def test_approximation_roughly(self):
        self.assert_qualification(
            "The server has roughly 8 GB of RAM.",
            "approximation",
            "roughly",
        )

    def test_uncertainty_may(self):
        self.assert_qualification(
            "Tokens may expire after 30 minutes.",
            "uncertainty",
            "may",
        )

    def test_uncertainty_might(self):
        self.assert_qualification(
            "Requests might fail.",
            "uncertainty",
            "might",
        )

    def test_uncertainty_probably(self):
        self.assert_qualification(
            "The service probably supports offline mode.",
            "uncertainty",
            "probably",
        )

    def test_numeric_lower_bound(self):
        self.assert_qualification(
            "The server has at least 8 GB of RAM.",
            "numeric_bounds",
            "at least",
        )

    def test_numeric_upper_bound(self):
        self.assert_qualification(
            "The server has at most 16 GB of RAM.",
            "numeric_bounds",
            "at most",
        )

    def test_exact_duration_is_unqualified(self):
        result = detect_semantic_qualification(
            "JWT tokens expire after 30 minutes."
        )

        self.assertFalse(result.is_qualified)
        self.assertEqual(result.categories, ())
        self.assertEqual(result.matched_terms, ())

    def test_exact_numeric_property_is_unqualified(self):
        result = detect_semantic_qualification(
            "The server has exactly 8 GB of RAM."
        )

        self.assertFalse(result.is_qualified)

    def test_universal_statement_is_unqualified(self):
        result = detect_semantic_qualification(
            "All uploaded documents are encrypted."
        )

        self.assertFalse(result.is_qualified)

    def test_word_boundary_protection(self):
        result = detect_semantic_qualification(
            "AwesomeDB stores documents."
        )

        self.assertFalse(result.is_qualified)

    def test_multiple_qualification_categories(self):
        result = detect_semantic_qualification(
            "Some tokens usually expire after "
            "approximately 30 minutes."
        )

        self.assertTrue(result.is_qualified)

        self.assertEqual(
            set(result.categories),
            {"existential", "frequency", "approximation"},
        )

        self.assertEqual(
            set(result.matched_terms),
            {"some", "usually", "approximately"},
        )

    def test_case_and_whitespace_normalization(self):
        self.assert_qualification(
            "The server has AT   LEAST 8 GB of RAM.",
            "numeric_bounds",
            "at least",
        )

    def test_invalid_input_type(self):
        for value in [None, 123, [], {}]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    detect_semantic_qualification(value)

    def test_invalid_input_length(self):
        for value in ["", "   ", "x" * 2001]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    detect_semantic_qualification(value)

    def test_result_is_immutable(self):
        result = detect_semantic_qualification(
            "Some users can upload documents."
        )

        with self.assertRaises(FrozenInstanceError):
            result.categories = ()


if __name__ == "__main__":
    unittest.main()

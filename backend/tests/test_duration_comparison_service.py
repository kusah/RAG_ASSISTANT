import unittest

from dataclasses import FrozenInstanceError
from decimal import Decimal

from evaluation.offline_qa.duration_comparison_service import (
    extract_duration,
    matching_duration_property,
    build_duration_claim_signature,
    matching_duration_claim_scope,
)


class TestDurationExtraction(unittest.TestCase):

    def test_valid_duration_extraction(self):
        cases = [
            ("after 30 minutes", "after", "30", "minute"),
            ("for 90 days", "for", "90", "day"),
            ("after 2.5 hours", "after", "2.5", "hour"),
            ("after 1 second", "after", "1", "second"),
            ("for 2 weeks", "for", "2", "week"),
            ("AFTER   30 MINUTES", "after", "30", "minute"),
        ]

        for phrase, preposition, value, unit in cases:
            with self.subTest(phrase=phrase):
                result = extract_duration(phrase)

                self.assertIsNotNone(result)
                self.assertEqual(result.preposition, preposition)
                self.assertEqual(result.value, Decimal(value))
                self.assertEqual(result.unit, unit)
                self.assertEqual(
                    result.signature,
                    f"{preposition} <NUM> {unit}",
                )

    def test_unsupported_duration_formats(self):
        cases = [
            "in 2025",
            "in January 2026",
            "after January 2026",
            "when caching is enabled",
            "after version 30",
            "after 30 to 60 minutes",
            "after at least 30 minutes",
            "after at most 30 minutes",
            "after 2 hours 30 minutes",
            "after -30 minutes",
            "after 0 minutes",
        ]

        for phrase in cases:
            with self.subTest(phrase=phrase):
                self.assertIsNone(extract_duration(phrase))

    def test_invalid_input_type(self):
        for value in [None, 30, [], {}]:
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    extract_duration(value)

    def test_invalid_input_length(self):
        for value in ["", "   ", "x" * 201]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    extract_duration(value)

    def test_result_is_immutable(self):
        result = extract_duration("after 30 minutes")

        with self.assertRaises(FrozenInstanceError):
            result.value = Decimal("60")


class TestDurationPropertyComparison(unittest.TestCase):

    def test_matching_duration_properties(self):
        cases = [
            ("after 30 minutes", "after 60 minutes"),
            ("for 30 days", "for 90 days"),
            ("after 1 minute", "after 2 minutes"),
            ("for 2.5 hours", "for 3.5 hours"),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                self.assertTrue(
                    matching_duration_property(first, second)
                )

    def test_nonmatching_duration_properties(self):
        cases = [
            ("after 30 minutes", "after 30 minutes"),
            ("after 30 minutes", "after 30.0 minutes"),
            ("after 30 seconds", "after 60 minutes"),
            ("after 30 minutes", "for 60 minutes"),
            ("after 60 minutes", "after 1 hour"),
            ("in 2025", "in 2026"),
            ("after 30 minutes", "after at least 60 minutes"),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                self.assertFalse(
                    matching_duration_property(first, second)
                )

    def test_property_comparison_symmetry(self):
        first = "after 30 minutes"
        second = "after 60 minutes"

        self.assertEqual(
            matching_duration_property(first, second),
            matching_duration_property(second, first),
        )


class TestDurationClaimScope(unittest.TestCase):

    def test_valid_expiration_scope(self):
        self.assertTrue(
            matching_duration_claim_scope(
                "JWT tokens expire after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
                "after 30 minutes",
                "after 60 minutes",
            )
        )

    def test_valid_retention_scope(self):
        self.assertTrue(
            matching_duration_claim_scope(
                "Database backups are retained for 30 days.",
                "Database backups are retained for 90 days.",
                "for 30 days",
                "for 90 days",
            )
        )

    def test_scope_mismatches(self):
        cases = [
            (
                "Access tokens expire after 30 minutes.",
                "Refresh tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens expired after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens usually expire after 30 minutes.",
                "JWT tokens always expire after 60 minutes.",
            ),
            (
                "Some JWT tokens expire after 30 minutes.",
                "Other JWT tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens may expire after 30 minutes.",
                "JWT tokens expire after 60 minutes.",
            ),
            (
                "Production tokens expire after 30 minutes.",
                "Development tokens expire after 60 minutes.",
            ),
            (
                "Version 1 tokens expire after 30 minutes.",
                "Version 2 tokens expire after 60 minutes.",
            ),
            (
                "JWT tokens expire after 30 minutes in 2025.",
                "JWT tokens expire after 60 minutes in 2026.",
            ),
        ]

        for first, second in cases:
            with self.subTest(first=first, second=second):
                self.assertFalse(
                    matching_duration_claim_scope(
                        first,
                        second,
                        "after 30 minutes",
                        "after 60 minutes",
                    )
                )

    def test_multiple_durations_rejected(self):
        result = build_duration_claim_signature(
            "Tokens expire after 30 minutes or after 60 minutes.",
            "after 30 minutes",
        )

        self.assertIsNone(result)

    def test_missing_duration_rejected(self):
        result = build_duration_claim_signature(
            "JWT tokens expire automatically.",
            "after 30 minutes",
        )

        self.assertIsNone(result)

    def test_incorrect_duration_reference_rejected(self):
        result = build_duration_claim_signature(
            "JWT tokens expire after 30 minutes.",
            "after 60 minutes",
        )

        self.assertIsNone(result)

    def test_equivalent_values_not_conflicting(self):
        self.assertFalse(
            matching_duration_claim_scope(
                "JWT tokens expire after 30 minutes.",
                "JWT tokens expire after 30.0 minutes.",
                "after 30 minutes",
                "after 30.0 minutes",
            )
        )

    def test_case_and_whitespace_normalization(self):
        self.assertTrue(
            matching_duration_claim_scope(
                "JWT tokens expire after 30 minutes.",
                "JWT TOKENS EXPIRE AFTER   60 MINUTES.",
                "after 30 minutes",
                "after 60 minutes",
            )
        )

    def test_scope_comparison_symmetry(self):
        first = "JWT tokens expire after 30 minutes."
        second = "JWT tokens expire after 60 minutes."

        forward = matching_duration_claim_scope(
            first, second,
            "after 30 minutes", "after 60 minutes",
        )

        reverse = matching_duration_claim_scope(
            second, first,
            "after 60 minutes", "after 30 minutes",
        )

        self.assertTrue(forward)
        self.assertEqual(forward, reverse)

    def test_invalid_claim_type(self):
        with self.assertRaises(TypeError):
            build_duration_claim_signature(
                123,
                "after 30 minutes",
            )

    def test_invalid_claim_length(self):
        for claim in ["", "   ", "x" * 2001]:
            with self.subTest(claim=claim):
                with self.assertRaises(ValueError):
                    build_duration_claim_signature(
                        claim,
                        "after 30 minutes",
                    )


if __name__ == "__main__":
    unittest.main()

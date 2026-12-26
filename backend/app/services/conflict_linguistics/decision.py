from app.schemas.conflict import (
    CONTRADICTION_THRESHOLD as THRESHOLD,
)

from app.services.conflict_linguistics.claim_extraction_service import (
    extract_claim_features,
)

from app.services.conflict_linguistics.context_comparability_service import (
    compare_features,
    ComparabilityStatus,
)

from app.services.conflict_linguistics.property_value_service import (
    build_safe_property_signature,
)

from app.services.conflict_linguistics.duration_comparison_service import (
    matching_duration_claim_scope,
)

from app.services.conflict_linguistics.semantic_qualification_service import (
    detect_semantic_qualification,
)

DURATION_PREDICATES = frozenset({
    "expire",
    "retain",
})

def compare_numeric_properties(first, second):

    if len(first.objects) != 1:
        return False

    if len(second.objects) != 1:
        return False

    first_property = build_safe_property_signature(
        first.objects[0]
    )

    second_property = build_safe_property_signature(
        second.objects[0]
    )

    if (
        first_property.ambiguous
        or second_property.ambiguous
    ):
        return False

    if not (
        first_property.masking_applied
        and second_property.masking_applied
    ):
        return False

    if (
        first_property.signature
        != second_property.signature
    ):
        return False

    if (
        first_property.numeric_values
        == second_property.numeric_values
    ):
        return False

    return True

def predict_b5(row, threshold=THRESHOLD):

    forward = row["forward"]["contradiction"]
    reverse = row["reverse"]["contradiction"]

    if max(forward, reverse) < threshold:

        return {
            "prediction": False,
            "reason": "Both NLI scores below threshold.",
        }

    if min(forward, reverse) < threshold:

        return {
            "prediction": None,
            "reason": "Directional NLI disagreement.",
        }

    try:

        first = extract_claim_features(
            row["statement_a"]
        )

        second = extract_claim_features(
            row["statement_b"]
        )

    except ValueError as error:

        return {
            "prediction": None,
            "reason": f"Unsupported claim structure: {error}",
        }

    comparison = compare_features(
        first,
        second,
    )

    if (
        comparison.status
        == ComparabilityStatus.COMPARABLE
    ):

        return {
            "prediction": True,
            "reason": "Bidirectional contradiction and matching structure.",
        }

    structural_match = (
        comparison.subject_match
        and comparison.subject_head_match
        and comparison.predicate_match
        and comparison.context_match
        and comparison.modal_match
        and not first.complex_structure
        and not second.complex_structure
    )

    if (
        structural_match
        and compare_numeric_properties(first, second)
    ):

        return {
            "prediction": True,
            "reason": "Bidirectional contradiction and matching numeric property.",
        }

    return {
        "prediction": None,
        "reason": " | ".join(comparison.reasons),
    }

def predict_b6(row, threshold=THRESHOLD):

    baseline = predict_b5(row, threshold)

    if baseline["prediction"] is not None:
        return baseline

    forward = row["forward"]["contradiction"]
    reverse = row["reverse"]["contradiction"]

    if min(forward, reverse) < threshold:
        return baseline

    try:
        first = extract_claim_features(
            row["statement_a"]
        )

        second = extract_claim_features(
            row["statement_b"]
        )

    except ValueError:
        return baseline

    comparison = compare_features(
        first,
        second,
    )

    if not (
        comparison.subject_match
        and comparison.subject_head_match
        and comparison.predicate_match
        and comparison.object_match
        and comparison.modal_match
    ):
        return baseline

    if (
        first.complex_structure
        or second.complex_structure
    ):
        return baseline

    if first.negated or second.negated:
        return baseline

    if first.modals or second.modals:
        return baseline

    if first.predicate not in DURATION_PREDICATES:
        return baseline

    if len(first.context_phrases) != 1:
        return baseline

    if len(second.context_phrases) != 1:
        return baseline

    if len(first.numeric_features) != 1:
        return baseline

    if len(second.numeric_features) != 1:
        return baseline

    if (
        first.numeric_features[0].dependency
        != "nummod"
        or second.numeric_features[0].dependency
        != "nummod"
    ):
        return baseline

    try:
        matches = matching_duration_claim_scope(
            row["statement_a"],
            row["statement_b"],
            first.context_phrases[0],
            second.context_phrases[0],
        )

    except ValueError:
        return baseline

    if not matches:
        return baseline

    return {
        "prediction": True,
        "reason": (
            "Bidirectional contradiction and "
            "scope-preserving duration comparison."
        ),
    }

def predict_b7(row, threshold=THRESHOLD):

    baseline = predict_b6(row, threshold)

    if baseline["prediction"] is not True:
        return baseline

    try:
        first = detect_semantic_qualification(
            row["statement_a"]
        )

        second = detect_semantic_qualification(
            row["statement_b"]
        )

    except (TypeError, ValueError):
        return {
            "prediction": None,
            "reason": (
                "Semantic qualification validation failed."
            ),
        }

    if first.is_qualified or second.is_qualified:

        categories = sorted(
            set(first.categories)
            | set(second.categories)
        )

        return {
            "prediction": None,
            "reason": (
                "Semantic qualification requires abstention: "
                + ", ".join(categories)
            ),
        }

    return baseline

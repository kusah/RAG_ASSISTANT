import logging

from collections import deque
from dataclasses import dataclass

from app.schemas.conflict import (
    MAX_SOURCE_CLAIMS,
    MAX_CANDIDATE_PAIRS,
    MAX_EVALUATED_PAIRS,
    SourceClaim,
    ClaimPair,
)

from app.schemas.conflict import BidirectionalNLIScores

from app.schemas.verification import NLIPrediction

from app.services.claim_verification_service import NLIProvider

from app.schemas.conflict import (
    CONTRADICTION_THRESHOLD,
    ConflictFinding,
)

from app.services.conflict_linguistics.decision import (
    predict_b7,
)

from time import perf_counter

from app.schemas.conflict import (
    ConflictAnalysis,
    ConflictStatistics,
)

from app.services.evidence_context_service import (
    EvidenceContext,
    EvidenceItem,
)

from app.services.source_claim_extraction_service import (
    extract_source_claims,
)

from app.services.nli_provider import get_nli_provider

@dataclass(frozen=True)
class ConflictPairSelection:

    pairs: tuple[ClaimPair, ...]
    candidate_pairs: int
    skipped_pairs: int


def select_conflict_pairs(
    claims: tuple[SourceClaim, ...],
) -> ConflictPairSelection:

    if not isinstance(claims, tuple):
        raise TypeError("Claims must be a tuple.")

    if len(claims) > MAX_SOURCE_CLAIMS:
        raise ValueError("Too many source claims.")

    validated_claims = []

    seen_claim_ids = set()
    seen_spans = set()
    evidence_documents = {}

    # Validate the entire claim inventory.
    for claim in claims:

        if not isinstance(claim, SourceClaim):
            raise TypeError("Invalid source claim.")

        claim = SourceClaim.model_validate(claim)

        if claim.claim_id in seen_claim_ids:
            raise ValueError("Duplicate source claim ID.")

        seen_claim_ids.add(claim.claim_id)

        span_key = (
            claim.evidence_id,
            claim.start_char,
            claim.end_char,
        )

        if span_key in seen_spans:
            raise ValueError("Duplicate source claim span.")

        seen_spans.add(span_key)

        existing_document = evidence_documents.setdefault(
            claim.evidence_id,
            claim.document_id,
        )

        if existing_document != claim.document_id:
            raise ValueError(
                "Evidence document identity mismatch."
            )

        validated_claims.append(claim)

    grouped_pairs = {}
    candidate_count = 0

    # Each unordered pair is generated exactly once.
    #
    # Earlier positions are considered first because
    # the extractor returns evidence in deterministic
    # round-robin order.

    for right_index in range(len(validated_claims)):

        right = validated_claims[right_index]

        for left_index in range(right_index):

            left = validated_claims[left_index]

            if left.document_id == right.document_id:
                continue

            document_pair = tuple(sorted((
                left.document_id,
                right.document_id,
            )))

            queue = grouped_pairs.setdefault(
                document_pair,
                deque(),
            )

            queue.append((left, right))

            candidate_count += 1

    if candidate_count > MAX_CANDIDATE_PAIRS:
        raise ValueError("Candidate pair limit exceeded.")

    selected_pairs = []

    queues = deque(grouped_pairs.values())

    # Round-robin across document pairs to avoid
    # spending the entire inference budget on one
    # pair of documents.

    while queues and len(selected_pairs) < MAX_EVALUATED_PAIRS:

        queue = queues.popleft()

        left, right = queue.popleft()

        selected_pairs.append(
            ClaimPair(
                left=left,
                right=right,
            )
        )

        if queue:
            queues.append(queue)

    return ConflictPairSelection(
        pairs=tuple(selected_pairs),
        candidate_pairs=candidate_count,
        skipped_pairs=(
            candidate_count - len(selected_pairs)
        ),
    )

def _validate_nli_prediction(
    prediction,
) -> NLIPrediction:

    if not isinstance(prediction, NLIPrediction):
        raise TypeError("Invalid NLI prediction.")

    # Revalidate probability bounds and probability sum.
    return NLIPrediction.model_validate(
        prediction.model_dump()
    )


def score_conflict_pair(
    pair: ClaimPair,
    provider: NLIProvider,
) -> BidirectionalNLIScores:

    if not isinstance(pair, ClaimPair):
        raise TypeError("Invalid conflict pair.")

    pair = ClaimPair.model_validate(pair)

    if not callable(getattr(provider, "predict", None)):
        raise TypeError("Invalid NLI provider.")

    forward = _validate_nli_prediction(
        provider.predict(
            pair.left.text,
            pair.right.text,
        )
    )

    reverse = _validate_nli_prediction(
        provider.predict(
            pair.right.text,
            pair.left.text,
        )
    )

    return BidirectionalNLIScores(
        forward=forward,
        reverse=reverse,
    )



def classify_conflict_pair(
    pair: ClaimPair,
    scores: BidirectionalNLIScores,
) -> ConflictFinding:

    if not isinstance(pair, ClaimPair):
        raise TypeError("Invalid conflict pair.")

    if not isinstance(scores, BidirectionalNLIScores):
        raise TypeError("Invalid bidirectional NLI scores.")

    pair = ClaimPair.model_validate(pair)

    scores = BidirectionalNLIScores.model_validate(
        scores
    )

    forward = scores.forward.contradiction
    reverse = scores.reverse.contradiction

    threshold = CONTRADICTION_THRESHOLD

    # Both predictions are below the threshold.

    if max(forward, reverse) < threshold:

        decision = "no_conflict_detected"

        reason = "Both NLI scores below threshold."

    # One direction indicates potential contradiction.

    elif min(forward, reverse) < threshold:

        decision = "uncertain"

        reason = "Directional NLI disagreement."

    else:

        # Adapter for the exact frozen B7 decision logic.
        # No additional NLI inference is performed.

        row = {
            "statement_a": pair.left.text,
            "statement_b": pair.right.text,
            "forward": {
                "contradiction": forward,
            },
            "reverse": {
                "contradiction": reverse,
            },
        }

        result = predict_b7(
            row,
            threshold,
        )

        prediction = result["prediction"]
        reason = result["reason"]

        if prediction is True:

            decision = "conflict"

        elif prediction is None:

            decision = "uncertain"

        elif prediction is False:

            decision = "no_conflict_detected"

        else:

            raise ValueError(
                "Invalid conflict qualification result."
            )

    return ConflictFinding(
        pair=pair,
        scores=scores,
        decision=decision,
        reason=reason,
    )


logger = logging.getLogger(__name__)


def analyze_conflicts(
    context: EvidenceContext,
    provider: NLIProvider | None = None,
) -> ConflictAnalysis:

    started = perf_counter()

    def elapsed_ms():

        return (perf_counter() - started) * 1000

    if not isinstance(context, EvidenceContext):
        raise TypeError("Invalid evidence context.")

    if not isinstance(context.items, tuple):
        raise TypeError("Evidence items must be a tuple.")

    if any(
        not isinstance(item, EvidenceItem)
        for item in context.items
    ):
        raise TypeError("Invalid evidence item.")

    if (
        provider is not None
        and not callable(getattr(provider, "predict", None))
    ):
        raise TypeError("Invalid NLI provider.")

    # Cross-document analysis requires multiple documents.

    document_ids = {
        item.document_id
        for item in context.items
    }

    if len(document_ids) < 2:

        return ConflictAnalysis(
            status="not_applicable",
            elapsed_ms=elapsed_ms(),
        )

    # Extract provenance-validated source claims.

    try:

        extraction = extract_source_claims(context)

    except (RuntimeError, OSError, ImportError) as error:

        logger.warning(
            "Conflict extraction failed: %s",
            type(error).__name__,
        )

        return ConflictAnalysis(
            status="failed",
            elapsed_ms=elapsed_ms(),
        )

    claims = extraction.claims

    # Generate deterministic, bounded candidate pairs.

    selection = select_conflict_pairs(claims)

    findings = []

    failed_pairs = 0

    skipped_pairs = selection.skipped_pairs

    if selection.pairs:

        # Obtain the model only when comparisons are required.

        if provider is None:

            try:

                provider = get_nli_provider()

            except Exception as error:

                logger.warning(
                    "Conflict NLI provider unavailable: %s",
                    type(error).__name__,
                )

                # No inference attempts occurred.
                skipped_pairs += len(selection.pairs)

        if provider is not None:

            for pair in selection.pairs:

                try:

                    scores = score_conflict_pair(
                        pair,
                        provider,
                    )

                    finding = classify_conflict_pair(
                        pair,
                        scores,
                    )

                    findings.append(finding)

                except Exception as error:

                    failed_pairs += 1

                    logger.warning(
                        "Conflict pair evaluation failed: %s",
                        type(error).__name__,
                    )

    statistics = ConflictStatistics(
        source_claims=len(claims),
        omitted_claims=extraction.omitted_claims,
        candidate_pairs=selection.candidate_pairs,
        evaluated_pairs=len(findings),
        failed_pairs=failed_pairs,
        skipped_pairs=skipped_pairs,
    )

    incomplete = bool(
        statistics.omitted_claims
        or statistics.failed_pairs
        or statistics.skipped_pairs
    )

    if not findings:

        if (
            statistics.candidate_pairs == 0
            and statistics.omitted_claims > 0
        ):

            status = "partial"

        else:

            status = "failed"

    elif incomplete:

        status = "partial"

    else:

        status = "completed"

    return ConflictAnalysis(
        status=status,
        claims=claims,
        findings=tuple(findings),
        statistics=statistics,
        elapsed_ms=elapsed_ms(),
    )

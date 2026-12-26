from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

from app.schemas.verification import NLIPrediction


MAX_SOURCE_CLAIMS = 40
MAX_CLAIM_LENGTH = 1000
MAX_EVALUATED_PAIRS = 20

MAX_CANDIDATE_PAIRS = (
    MAX_SOURCE_CLAIMS * (MAX_SOURCE_CLAIMS - 1) // 2
)

CONTRADICTION_THRESHOLD = 0.80


ConflictDecision = Literal[
    "conflict",
    "uncertain",
    "no_conflict_detected",
]

AnalysisStatus = Literal[
    "not_run",
    "not_applicable",
    "completed",
    "partial",
    "failed",
]


class ConflictSchema(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
        revalidate_instances="always",
    )


class SourceClaim(ConflictSchema):

    claim_id: str = Field(
        pattern=r"^C[1-9][0-9]*$"
    )

    evidence_id: str = Field(
        pattern=r"^E[1-9][0-9]*$"
    )

    document_id: int = Field(gt=0)

    text: str = Field(
        min_length=1,
        max_length=MAX_CLAIM_LENGTH,
    )

    start_char: int = Field(ge=0, lt=50000)

    end_char: int = Field(gt=0, le=50000)

    @model_validator(mode="after")
    def validate_span(self):

        if not self.text.strip():
            raise ValueError("Blank source claim.")

        if self.end_char <= self.start_char:
            raise ValueError("Invalid claim offsets.")

        if self.end_char - self.start_char != len(self.text):
            raise ValueError("Claim span length mismatch.")

        return self


class ClaimPair(ConflictSchema):

    left: SourceClaim
    right: SourceClaim

    @model_validator(mode="after")
    def validate_pair(self):

        if self.left.claim_id == self.right.claim_id:
            raise ValueError("Duplicate claim ID in pair.")

        if self.left.document_id == self.right.document_id:
            raise ValueError("Cross-document pair required.")

        if self.left.evidence_id == self.right.evidence_id:
            raise ValueError("Distinct evidence required.")

        return self

    @property
    def pair_key(self) -> tuple[str, str]:

        return tuple(sorted((
            self.left.claim_id,
            self.right.claim_id,
        )))


class BidirectionalNLIScores(ConflictSchema):

    forward: NLIPrediction
    reverse: NLIPrediction

    @computed_field
    @property
    def minimum_contradiction(self) -> float:

        return min(
            self.forward.contradiction,
            self.reverse.contradiction,
        )

    @computed_field
    @property
    def maximum_contradiction(self) -> float:

        return max(
            self.forward.contradiction,
            self.reverse.contradiction,
        )


class ConflictFinding(ConflictSchema):

    pair: ClaimPair

    scores: BidirectionalNLIScores

    decision: ConflictDecision

    reason: str = Field(
        min_length=1,
        max_length=1000,
    )

    @computed_field
    @property
    def screening_positive(self) -> bool:

        return (
            self.scores.minimum_contradiction
            >= CONTRADICTION_THRESHOLD
        )

    @computed_field
    @property
    def potential_conflict(self) -> bool:

        return (
            self.screening_positive
            and self.decision == "uncertain"
        )

    @model_validator(mode="after")
    def validate_decision(self):

        if not self.reason.strip():
            raise ValueError("Blank decision reason.")

        if (
            self.decision == "conflict"
            and not self.screening_positive
        ):
            raise ValueError(
                "Conflict requires bidirectional screening."
            )

        if (
            self.scores.maximum_contradiction
            >= CONTRADICTION_THRESHOLD
            and self.decision == "no_conflict_detected"
        ):
            raise ValueError(
                "Positive directional signal cannot be "
                "reported as no conflict detected."
            )

        if (
            self.scores.maximum_contradiction
            < CONTRADICTION_THRESHOLD
            and self.decision != "no_conflict_detected"
        ):
            raise ValueError(
                "Decision inconsistent with screening rule."
            )

        return self


class ConflictStatistics(ConflictSchema):

    source_claims: int = Field(
        default=0,
        ge=0,
        le=MAX_SOURCE_CLAIMS,
    )

    omitted_claims: int = Field(default=0, ge=0)

    candidate_pairs: int = Field(
        default=0,
        ge=0,
        le=MAX_CANDIDATE_PAIRS,
    )

    evaluated_pairs: int = Field(
        default=0,
        ge=0,
        le=MAX_EVALUATED_PAIRS,
    )

    failed_pairs: int = Field(
        default=0,
        ge=0,
        le=MAX_EVALUATED_PAIRS,
    )

    skipped_pairs: int = Field(
        default=0,
        ge=0,
        le=MAX_CANDIDATE_PAIRS,
    )

    @model_validator(mode="after")
    def validate_counts(self):

        maximum = (
            self.source_claims
            * (self.source_claims - 1)
            // 2
        )

        if self.candidate_pairs > maximum:
            raise ValueError("Impossible candidate count.")

        if (
            self.evaluated_pairs
            + self.failed_pairs
            + self.skipped_pairs
            != self.candidate_pairs
        ):
            raise ValueError("Inconsistent pair counts.")

        if (
            self.evaluated_pairs + self.failed_pairs
            > MAX_EVALUATED_PAIRS
        ):
            raise ValueError("Comparison budget exceeded.")

        return self


class ConflictAnalysis(ConflictSchema):

    status: AnalysisStatus = "not_run"

    claims: tuple[SourceClaim, ...] = Field(
        default=(),
        max_length=MAX_SOURCE_CLAIMS,
    )

    findings: tuple[ConflictFinding, ...] = Field(
        default=(),
        max_length=MAX_EVALUATED_PAIRS,
    )

    statistics: ConflictStatistics = Field(
        default_factory=ConflictStatistics,
    )

    elapsed_ms: float = Field(default=0.0, ge=0)

    @computed_field
    @property
    def verified_conflict_count(self) -> int:

        return sum(
            item.decision == "conflict"
            for item in self.findings
        )

    @computed_field
    @property
    def potential_conflict_count(self) -> int:

        return sum(
            item.potential_conflict
            for item in self.findings
        )

    @computed_field
    @property
    def uncertain_count(self) -> int:

        return sum(
            item.decision == "uncertain"
            for item in self.findings
        )

    @computed_field
    @property
    def no_conflict_detected_count(self) -> int:

        return sum(
            item.decision == "no_conflict_detected"
            for item in self.findings
        )

    @model_validator(mode="after")
    def validate_analysis(self):

        stats = self.statistics

        if len(self.claims) != stats.source_claims:
            raise ValueError("Source claim count mismatch.")

        if len(self.findings) != stats.evaluated_pairs:
            raise ValueError("Finding count mismatch.")

        claim_map = {
            claim.claim_id: claim
            for claim in self.claims
        }

        if len(claim_map) != len(self.claims):
            raise ValueError("Duplicate source claim ID.")

        spans = {
            (
                claim.evidence_id,
                claim.start_char,
                claim.end_char,
            )
            for claim in self.claims
        }

        if len(spans) != len(self.claims):
            raise ValueError("Duplicate source span.")

        # Validate evidence-to-document consistency.

        evidence_documents = {}

        document_claim_counts = {}

        for claim in self.claims:

            previous_document = evidence_documents.setdefault(
                claim.evidence_id,
                claim.document_id,
            )

            if previous_document != claim.document_id:
                raise ValueError(
                    "Evidence belongs to multiple documents."
                )

            document_claim_counts[claim.document_id] = (
                document_claim_counts.get(
                    claim.document_id, 0
                ) + 1
            )

        # Calculate the complete cross-document pair inventory.

        counts = tuple(document_claim_counts.values())

        expected_pairs = sum(
            left_count * right_count
            for index, left_count in enumerate(counts)
            for right_count in counts[index + 1:]
        )

        if stats.candidate_pairs != expected_pairs:
            raise ValueError(
                "Cross-document candidate count mismatch."
            )

        pair_keys = set()

        for finding in self.findings:

            pair = finding.pair

            for claim in (pair.left, pair.right):

                if claim_map.get(claim.claim_id) != claim:
                    raise ValueError(
                        "Unavailable or modified source claim."
                    )

            if pair.pair_key in pair_keys:
                raise ValueError("Duplicate claim pair.")

            pair_keys.add(pair.pair_key)

        incomplete = bool(
            stats.omitted_claims
            or stats.failed_pairs
            or stats.skipped_pairs
        )

        if self.status in {"not_run", "not_applicable"}:

            if (
                self.claims
                or self.findings
                or stats != ConflictStatistics()
            ):
                raise ValueError(
                    "Inactive analysis contains results."
                )

            if self.status == "not_run" and self.elapsed_ms != 0:
                raise ValueError("Analysis was not executed.")

        elif self.status == "completed":

            if incomplete or not self.findings:
                raise ValueError(
                    "Completed analysis is incomplete or empty."
                )

        elif self.status == "partial":

            if not incomplete:
                raise ValueError(
                    "Partial analysis requires omitted work."
                )

        elif self.status == "failed":

            if self.findings:
                raise ValueError(
                    "Failed analysis cannot contain findings."
                )

        return self


from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from app.schemas.verification import ClaimVerification


AnswerVerificationStatus = Literal[
    "verified",
    "partially_verified",
    "insufficient_evidence",
    "conflicting_evidence",
]


class VerifiedAnswer(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
    )

    status: AnswerVerificationStatus

    source_conflict: bool = False

    supported_claims: tuple[
        ClaimVerification, ...
    ] = ()

    rejected_claims: tuple[
        ClaimVerification, ...
    ] = ()

    conflicting_claims: tuple[
        ClaimVerification, ...
    ] = ()

    total_claims: int = Field(
        ge=0,
        le=20,
    )

    @property
    def supported_count(self) -> int:

        return len(self.supported_claims)

    @property
    def rejected_count(self) -> int:

        return len(self.rejected_claims)

    @property
    def conflicting_count(self) -> int:

        return len(self.conflicting_claims)

    @property
    def support_ratio(self) -> float:

        if self.total_claims == 0:
            return 0.0

        return (
            self.supported_count
            / self.total_claims
        )

    @model_validator(mode="after")
    def validate_consistency(self):

        # Validate total claim count

        actual_total = (
            self.supported_count
            + self.rejected_count
            + self.conflicting_count
        )

        if actual_total != self.total_claims:

            raise ValueError(
                "Claim counts are inconsistent."
            )

        # Validate supported claims

        if any(
            claim.status != "supported"
            for claim in self.supported_claims
        ):

            raise ValueError(
                "Invalid supported claim."
            )

        # Validate rejected claims

        if any(
            claim.status not in {
                "unsupported",
                "contradicted",
            }
            for claim in self.rejected_claims
        ):

            raise ValueError(
                "Invalid rejected claim."
            )

        # Validate conflicting claims

        if any(
            claim.status != "conflicting"
            for claim in self.conflicting_claims
        ):

            raise ValueError(
                "Invalid conflicting claim."
            )

        # Validate empty answers

        if self.total_claims == 0:

            if (
                self.status != "insufficient_evidence"
                or self.source_conflict
            ):

                raise ValueError(
                    "Empty answer must abstain."
                )

            return self

        # Preserve generation-stage conflict warning

        if self.source_conflict:

            expected_status = "conflicting_evidence"

        elif self.supported_count == self.total_claims:

            expected_status = "verified"

        elif self.supported_count > 0:

            expected_status = "partially_verified"

        elif self.conflicting_count > 0:

            expected_status = "conflicting_evidence"

        else:

            expected_status = "insufficient_evidence"

        # Validate final answer status

        if self.status != expected_status:

            raise ValueError(
                "Answer status is inconsistent "
                "with claim verification results."
            )

        return self

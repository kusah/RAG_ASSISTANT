from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)


class NLIPrediction(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        frozen=True,
        allow_inf_nan=False,
    )

    entailment: float = Field(ge=0, le=1)
    contradiction: float = Field(ge=0, le=1)
    neutral: float = Field(ge=0, le=1)

    @model_validator(mode="after")
    def validate_probabilities(self):

        total = (
            self.entailment
            + self.contradiction
            + self.neutral
        )

        if abs(total - 1.0) > 1e-5:

            raise ValueError(
                "NLI probabilities must sum to 1."
            )

        return self

    @property
    def predicted_label(self) -> str:

        return max(
            {
                "entailment": self.entailment,
                "contradiction": self.contradiction,
                "neutral": self.neutral,
            },
            key=lambda label: getattr(self, label),
        )


class EvidenceVerification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    evidence_id: str = Field(
        pattern=r"^E[1-9][0-9]*$"
    )

    prediction: NLIPrediction


class ClaimVerification(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
    )

    claim: str = Field(min_length=1)

    status: Literal[
        "supported",
        "contradicted",
        "unsupported",
        "conflicting",
    ]

    evidence_results: tuple[
        EvidenceVerification, ...
    ] = Field(min_length=1)
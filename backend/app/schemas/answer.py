from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class AnswerClaim(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    claim: str = Field(
        min_length=1,
        max_length=2000,
    )

    evidence_ids: list[str] = Field(
        min_length=1,
        max_length=20,
    )

    @field_validator("claim")
    @classmethod
    def validate_claim(cls, value: str) -> str:

        value = value.strip()

        if not value:
            raise ValueError("Claim cannot be empty.")

        return value

    @field_validator("evidence_ids")
    @classmethod
    def validate_evidence_ids(
        cls,
        values: list[str],
    ) -> list[str]:

        import re

        for value in values:

            if not re.fullmatch(r"E[1-9][0-9]*", value):

                raise ValueError("Invalid evidence ID.")

        if len(values) != len(set(values)):

            raise ValueError("Duplicate evidence IDs.")

        return values


class GeneratedAnswer(BaseModel):

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
    )

    status: Literal[
        "answered",
        "insufficient_evidence",
        "conflicting_evidence",
    ]

    claims: list[AnswerClaim] = Field(
        max_length=20,
    )

    @model_validator(mode="after")
    def validate_answer(self):

        if self.status == "insufficient_evidence":

            if self.claims:

                raise ValueError(
                    "Abstention cannot contain claims."
                )

        elif not self.claims:

            raise ValueError(
                "An answer must contain claims."
            )

        return self
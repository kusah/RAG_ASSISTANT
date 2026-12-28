from typing import Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    computed_field,
    model_validator,
)

from app.schemas.verified_answer import VerifiedAnswer



from app.schemas.conflict import ConflictAnalysis

from pydantic import field_validator


class QAEvidence(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    evidence_id: str = Field(
        pattern=r"^E[1-9][0-9]*$"
    )

    document_id: int = Field(gt=0)

    document_name: str = Field(min_length=1)

    page_number: int = Field(gt=0)

    chunk_index: int = Field(ge=0)

    text: str = Field(
        min_length=1,
        max_length=50000,
    )

    reranker_score: float

    @model_validator(mode="after")
    def validate_text(self):

        if not self.document_name.strip():

            raise ValueError(
                "Document name cannot be blank."
            )

        if not self.text.strip():

            raise ValueError(
                "Evidence text cannot be blank."
            )

        return self


class RetrievalStatistics(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
    )

    retrieved_candidates: int = Field(
        ge=0,
        le=100,
    )

    selected_evidence: int = Field(
        ge=0,
        le=20,
    )

    omitted_chunks: int = Field(
        ge=0,
        le=100,
    )

    total_characters: int = Field(
        ge=0,
        le=50000,
    )

    @model_validator(mode="after")
    def validate_counts(self):

        if (
            self.selected_evidence
            + self.omitted_chunks
            != self.retrieved_candidates
        ):

            raise ValueError(
                "Retrieval counts are inconsistent."
            )

        if (
            self.selected_evidence == 0
            and self.total_characters != 0
        ):

            raise ValueError(
                "Empty evidence must have zero characters."
            )

        if (
            self.selected_evidence > 0
            and self.total_characters
            < self.selected_evidence
        ):

            raise ValueError(
                "Invalid evidence character count."
            )

        return self


class PipelineTimings(BaseModel):

    conflict_analysis_ms: float = Field(
        default=0.0,
        ge=0,
    )


    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    retrieval_ms: float = Field(ge=0)

    context_ms: float = Field(ge=0)

    generation_ms: float = Field(ge=0)

    verification_ms: float = Field(ge=0)

    filtering_ms: float = Field(ge=0)

    total_ms: float = Field(ge=0)

    @computed_field
    @property
    def component_total_ms(self) -> float:

        return (
            self.retrieval_ms
            + self.context_ms
            + self.generation_ms
            + self.verification_ms
            + self.filtering_ms
            + self.conflict_analysis_ms
        )

    @model_validator(mode="after")
    def validate_total(self):

        # Small tolerance for floating-point arithmetic.

        if (
            self.component_total_ms
            > self.total_ms + 0.001
        ):

            raise ValueError(
                "Component timings exceed total time."
            )

        return self



class SourceMatchedExcerpt(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
    )

    status: Literal[
        "source_matched_unverified"
    ] = "source_matched_unverified"

    evidence_id: str = Field(
        pattern=r"^E[1-9][0-9]*$"
    )

    text: str = Field(
        min_length=1,
        max_length=1000,
    )

    start_char: int = Field(ge=0)

    end_char: int = Field(gt=0)

    @model_validator(mode="after")
    def validate_span(self):

        if not self.text.strip():
            raise ValueError("Source excerpt cannot be blank.")

        if self.start_char >= self.end_char:
            raise ValueError("Invalid source excerpt offsets.")

        if (
            self.end_char - self.start_char
            != len(self.text)
        ):
            raise ValueError("Source excerpt length mismatch.")

        return self


class VerifiedQAResponse(BaseModel):

    conflict_analysis: ConflictAnalysis = Field(
        default_factory=ConflictAnalysis,
    )

    answer_mode: Literal[
        "generative",
        "extractive",
    ] = "generative"

    @model_validator(mode="after")
    def validate_conflict_provenance(self):

        analysis = self.conflict_analysis

        evidence_map = {
            item.evidence_id: item
            for item in self.evidence
        }

        document_ids = {
            item.document_id
            for item in self.evidence
        }

        if analysis.status in {
            "completed", "partial", "failed"
        } and len(document_ids) < 2:

            raise ValueError(
                "Cross-document analysis requires "
                "multiple evidence documents."
            )

        if (
            analysis.status == "not_applicable"
            and len(document_ids) >= 2
        ):
            raise ValueError(
                "Multiple evidence documents are available."
            )

        for claim in analysis.claims:

            evidence = evidence_map.get(
                claim.evidence_id
            )

            if evidence is None:
                raise ValueError(
                    "Conflict claim references unavailable evidence."
                )

            if claim.document_id != evidence.document_id:
                raise ValueError(
                    "Conflict claim document mismatch."
                )

            if not (
                0 <= claim.start_char
                < claim.end_char
                <= len(evidence.text)
            ):
                raise ValueError(
                    "Conflict claim offsets exceed evidence bounds."
                )

            original = evidence.text[
                claim.start_char:claim.end_char
            ]

            if original != claim.text:
                raise ValueError(
                    "Conflict claim text does not match evidence."
                )

        if abs(
            analysis.elapsed_ms
            - self.timings.conflict_analysis_ms
        ) > 0.001:

            raise ValueError(
                "Conflict analysis timing mismatch."
            )

        return self


    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
    )

    question: str = Field(
        min_length=1,
        max_length=4000,
    )

    answer: VerifiedAnswer

    source_matched_excerpts: tuple[
        SourceMatchedExcerpt, ...
    ] = Field(
        default=(),
        max_length=20,
    )


    evidence: tuple[QAEvidence, ...] = Field(
        default=(),
        max_length=20,
    )

    retrieval: RetrievalStatistics

    timings: PipelineTimings

    @computed_field
    @property
    def supported_count(self) -> int:

        return self.answer.supported_count

    @computed_field
    @property
    def rejected_count(self) -> int:

        return self.answer.rejected_count

    @computed_field
    @property
    def conflicting_count(self) -> int:

        return self.answer.conflicting_count

    @computed_field
    @property
    def support_ratio(self) -> float:

        return self.answer.support_ratio

    @model_validator(mode="after")
    def validate_consistency(self):

        if not self.question.strip():

            raise ValueError(
                "Question cannot be blank."
            )

        if (
            len(self.evidence)
            != self.retrieval.selected_evidence
        ):

            raise ValueError(
                "Evidence count does not match "
                "retrieval statistics."
            )

        actual_characters = sum(
            len(item.text)
            for item in self.evidence
        )

        if (
            actual_characters
            != self.retrieval.total_characters
        ):

            raise ValueError(
                "Evidence character count does not match."
            )

        evidence_ids = {
            item.evidence_id
            for item in self.evidence
        }

        if len(evidence_ids) != len(self.evidence):

            raise ValueError(
                "Duplicate evidence ID."
            )

        evidence_keys = {
            (item.document_id, item.chunk_index)
            for item in self.evidence
        }

        if len(evidence_keys) != len(self.evidence):

            raise ValueError(
                "Duplicate evidence chunk."
            )

        if (
            not self.evidence
            and self.answer.total_claims != 0
        ):

            raise ValueError(
                "Claims cannot exist without evidence."
            )

        all_claims = (
            self.answer.supported_claims
            + self.answer.rejected_claims
            + self.answer.conflicting_claims
        )

        for claim in all_claims:

            for result in claim.evidence_results:

                if result.evidence_id not in evidence_ids:

                    raise ValueError(
                        "Claim references unavailable evidence."
                    )

        return self



    @model_validator(mode="after")
    def validate_source_matched_excerpts(self):

        if not self.source_matched_excerpts:
            return self

        if self.answer_mode != "extractive":
            raise ValueError(
                "Source excerpts require extractive mode."
            )

        if self.answer.status not in {
            "insufficient_evidence",
            "partially_verified",
        }:
            raise ValueError(
                "Source excerpts require unverified claims."
            )

        if (
            self.answer.source_conflict
            or self.answer.conflicting_claims
            or any(
                finding.decision != "no_conflict_detected"
                for finding in self.conflict_analysis.findings
            )
        ):
            raise ValueError(
                "Source excerpts unavailable during conflict."
            )

        evidence_map = {
            item.evidence_id: item
            for item in self.evidence
        }

        seen = set()

        for excerpt in self.source_matched_excerpts:

            evidence = evidence_map.get(
                excerpt.evidence_id
            )

            if evidence is None:
                raise ValueError(
                    "Source excerpt references unknown evidence."
                )

            if excerpt.text in seen:
                raise ValueError(
                    "Duplicate source excerpt."
                )

            seen.add(excerpt.text)

            if excerpt.end_char > len(evidence.text):
                raise ValueError(
                    "Source excerpt exceeds evidence bounds."
                )

            original = evidence.text[
                excerpt.start_char:excerpt.end_char
            ]

            if original != excerpt.text:
                raise ValueError(
                    "Source excerpt does not match evidence."
                )

            matches = [
                claim
                for claim in self.answer.rejected_claims
                if claim.status == "unsupported"
                and claim.claim == excerpt.text
            ]

            if len(matches) != 1:
                raise ValueError(
                    "Source excerpt requires an unsupported claim."
                )

            claim = matches[0]

            cited_ids = {
                result.evidence_id
                for result in claim.evidence_results
            }

            if excerpt.evidence_id not in cited_ids:
                raise ValueError(
                    "Source excerpt is not cited by the claim."
                )

            if any(
                result.prediction.contradiction >= 0.80
                or result.prediction.entailment >= 0.80
                for result in claim.evidence_results
            ):
                raise ValueError(
                    "Source excerpt requires inconclusive NLI."
                )

        return self


class VerifiedQARequest(BaseModel):

    model_config = ConfigDict(
        strict=True,
        frozen=True,
        extra="forbid",
        allow_inf_nan=False,
    )

    query: str = Field(
        min_length=1,
        max_length=4000,
    )

    document_id: int | None = Field(
        default=None,
        gt=0,
    )

    top_k: int = Field(
        default=5,
        ge=1,
        le=100,
    )

    candidate_k: int = Field(
        default=20,
        ge=1,
        le=100,
    )

    rerank_k: int = Field(
        default=10,
        ge=1,
        le=100,
    )

    context_aware: bool = False

    enable_conflict_analysis: bool = False

    answer_mode: Literal[
        "generative",
        "extractive",
    ] = "generative"

    @field_validator("query", mode="before")
    @classmethod
    def normalize_query(cls, value):

        if isinstance(value, str):

            return value.strip()

        return value

    @model_validator(mode="after")
    def validate_retrieval_parameters(self):

        if not (
            self.top_k
            <= self.rerank_k
            <= self.candidate_k
        ):

            raise ValueError(
                "Expected top_k <= rerank_k "
                "<= candidate_k <= 100."
            )

        return self

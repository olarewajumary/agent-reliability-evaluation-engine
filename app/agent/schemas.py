from datetime import datetime, timezone
from typing import Any, Literal
from uuid import UUID, uuid4
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)


class AgentTaskRequest(BaseModel):
    """Validate a task submitted to the agent."""

    model_config = ConfigDict(extra="forbid")

    objective: str = Field(
        min_length=1,
        max_length=2000,
    )
    context: dict[str, Any] = Field(default_factory=dict)

    @field_validator("objective")
    @classmethod
    def objective_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("Objective must not be blank.")

        return normalized


class AgentTask(BaseModel):
    """Represent a validated task inside the application."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID = Field(default_factory=uuid4)
    objective: str = Field(
        min_length=1,
        max_length=2000,
    )
    context: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )


class PlannedAction(BaseModel):
    """A single action proposed by the agent planner."""

    model_config = ConfigDict(extra="forbid")

    tool_name: str = Field(min_length=1, max_length=100)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @field_validator("tool_name")
    @classmethod
    def tool_name_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("Tool name must not be blank.")

        return normalized


class ExecutionPlan(BaseModel):
    """A structured plan proposed for an agent task."""

    model_config = ConfigDict(extra="forbid")

    rationale: str = Field(min_length=1, max_length=1000)
    actions: list[PlannedAction] = Field(min_length=1, max_length=10)

    @field_validator("rationale")
    @classmethod
    def rationale_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()

        if not normalized:
            raise ValueError("Plan rationale must not be blank.")

        return normalized


class EvidenceItem(BaseModel):
    """Represent attributable evidence from an untrusted external source."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str = Field(min_length=1)
    tool_name: str = Field(min_length=1)
    source_id: str | None = None
    content: str = Field(min_length=1)
    metadata: dict[str, Any] = Field(default_factory=dict)

    trust_level: Literal["untrusted"] = "untrusted"


class GeneratedClaim(BaseModel):
    """A single factual statement with its own evidence references."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1, max_length=2000)
    evidence_ids: list[str] = Field(min_length=1)

    @field_validator("claim")
    @classmethod
    def claim_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Claim must not be blank.")
        return normalized


class ClaimGroundingAssessment(BaseModel):
    """Record the verifier's assessment of one generated claim."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(min_length=1)
    evidence_ids: list[str] = Field(min_length=1)
    verdict: str = Field(
        pattern="^(supported|contradicted|insufficient)$"
    )
    rationale: str = Field(min_length=1, max_length=2000)
    verifier: str = "ollama"


class GeneratedAnswer(BaseModel):
    """Represent a response as independently verifiable claims."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[str] = Field(default_factory=list)
    claims: list[GeneratedClaim] = Field(min_length=1)

    @field_validator("answer")
    @classmethod
    def answer_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Generated answer must not be blank.")
        return normalized


class AgentExecutionResult(BaseModel):
    """Represent the outcome of an agent task execution."""

    model_config = ConfigDict(extra="forbid")

    task_id: UUID
    status: str = Field(min_length=1)
    tool_results: list[dict[str, Any]] = Field(default_factory=list)
    plan: ExecutionPlan | None = None
    message: str = Field(min_length=1)

    evidence: list[EvidenceItem] = Field(default_factory=list)
    final_answer: str | None = None
    cited_evidence_ids: list[str] = Field(default_factory=list)
    response_status: str = "not_generated"

    claim_assessments: list[ClaimGroundingAssessment] = Field(
        default_factory=list
    )
    grounding_status: str = "not_assessed"

    @field_validator("status", "message", "response_status", "grounding_status")
    @classmethod
    def values_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("Value must not be blank.")
        return normalized

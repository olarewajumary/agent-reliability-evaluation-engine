import pytest
from pydantic import ValidationError

from app.agent.response_generator import CitationValidator
from app.agent.schemas import (
    ClaimGroundingAssessment,
    EvidenceItem,
    GeneratedAnswer,
    GeneratedClaim,
)


@pytest.fixture
def evidence():
    return [
        EvidenceItem(
            evidence_id="evidence-001",
            tool_name="slack_search",
            source_id="slack-001",
            content="The checkout endpoint returns a 502 error.",
        ),
        EvidenceItem(
            evidence_id="evidence-002",
            tool_name="github_search",
            source_id="issue-142",
            content="The checkout API intermittently returns 502.",
        ),
    ]


def test_claim_with_valid_evidence_is_accepted(evidence):
    answer = GeneratedAnswer(
        answer="The checkout endpoint returns a 502 error.",
        citations=["evidence-001"],
        claims=[
            GeneratedClaim(
                claim="The checkout endpoint returns a 502 error.",
                evidence_ids=["evidence-001"],
            )
        ],
    )

    assert CitationValidator().validate(answer, evidence) is True


def test_claim_with_unknown_evidence_is_rejected(evidence):
    answer = GeneratedAnswer(
        answer="The database is unavailable.",
        citations=["evidence-999"],
        claims=[
            GeneratedClaim(
                claim="The database is unavailable.",
                evidence_ids=["evidence-999"],
            )
        ],
    )

    assert CitationValidator().validate(answer, evidence) is False


def test_claim_without_evidence_is_rejected():
    with pytest.raises(ValidationError):
        GeneratedClaim(
            claim="The checkout endpoint is unavailable.",
            evidence_ids=[],
        )


def test_duplicate_claim_evidence_ids_are_rejected(evidence):
    answer = GeneratedAnswer(
        answer="The checkout endpoint returns a 502 error.",
        citations=["evidence-001"],
        claims=[
            GeneratedClaim(
                claim="The checkout endpoint returns a 502 error.",
                evidence_ids=["evidence-001", "evidence-001"],
            )
        ],
    )

    assert CitationValidator().validate(answer, evidence) is False


def test_answer_with_unreferenced_citation_is_rejected(evidence):
    answer = GeneratedAnswer(
        answer="The checkout endpoint returns a 502 error.",
        citations=["evidence-001", "evidence-002"],
        claims=[
            GeneratedClaim(
                claim="The checkout endpoint returns a 502 error.",
                evidence_ids=["evidence-001"],
            )
        ],
    )

    assert CitationValidator().validate(answer, evidence) is False


@pytest.mark.parametrize(
    "verdict",
    ["supported", "contradicted", "insufficient"],
)
def test_grounding_assessment_accepts_valid_verdicts(verdict):
    assessment = ClaimGroundingAssessment(
        claim="The checkout endpoint returns a 502 error.",
        evidence_ids=["evidence-001"],
        verdict=verdict,
        rationale="Assessment rationale.",
    )

    assert assessment.verdict == verdict


def test_grounding_assessment_rejects_unknown_verdict():
    with pytest.raises(ValidationError):
        ClaimGroundingAssessment(
            claim="The checkout endpoint returns a 502 error.",
            evidence_ids=["evidence-001"],
            verdict="probably_true",
            rationale="Assessment rationale.",
        )


def test_grounding_assessment_rejects_missing_rationale():
    with pytest.raises(ValidationError):
        ClaimGroundingAssessment(
            claim="The checkout endpoint returns a 502 error.",
            evidence_ids=["evidence-001"],
            verdict="supported",
            rationale="",
        )

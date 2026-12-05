from typing import Literal

from pydantic import BaseModel, Field

# How much each requirement counts towards the match percentage, and how much of that weight
# it earns for each status. Must-haves count double; a partial match earns half.
IMPORTANCE_WEIGHT = {"must_have": 2.0, "nice_to_have": 1.0}
STATUS_SCORE = {"met": 1.0, "partial": 0.5, "missing": 0.0}


class Requirement(BaseModel):
    requirement: str = Field(
        ...,
        description="One concrete requirement from the job description, in a few words, e.g. '3+ years of React'.",
    )
    importance: Literal["must_have", "nice_to_have"] = Field(
        ...,
        description=(
            "'must_have' if the JD says required/must/minimum or it is a core part of the role; "
            "'nice_to_have' if the JD says preferred/plus/bonus/nice to have."
        ),
    )
    required_years: int | None = Field(
        ...,
        description=(
            "Only for a requirement about TOTAL professional experience in general (e.g. '4+ years "
            "of experience building web applications'): the minimum number of years asked. Null "
            "for everything else, including years in one specific technology or field."
        ),
    )
    evidence: str = Field(
        ...,
        description=(
            "Written BEFORE deciding the status: where the resume shows it (skill, job or project, "
            "with specifics), or what exactly is missing or short. Never claim evidence the resume "
            "does not contain."
        ),
    )
    status: Literal["met", "partial", "missing"] = Field(
        ...,
        description=(
            "'met' if the resume clearly shows it; 'partial' if the resume shows something "
            "related or less than asked (e.g. fewer years); 'missing' if the resume does not show it."
        ),
    )


class MatchAnalysis(BaseModel):
    """What the LLM returns when comparing the resume with a job description."""

    document_type: Literal["job_description", "resume", "other"] = Field(
        ...,
        description=(
            "'job_description' if the document describes a role an employer is hiring for; "
            "'resume' if it describes a person's own experience (a resume or CV); 'other' otherwise. "
            "If it is not 'job_description', leave requirements and positives empty."
        ),
    )
    job_title: str | None = Field(..., description="The job title from the JD, or null if not given.")
    company: str | None = Field(..., description="The hiring company from the JD, or null if not given.")
    requirements: list[Requirement] = Field(
        ...,
        description="Every important requirement in the JD (usually 6 to 15), each assessed against the resume.",
    )
    positives: list[str] = Field(
        ...,
        description="The strongest points in the resume for this role, each specific and backed by the resume.",
    )
    summary: str = Field(
        ..., description="Written last: two or three sentences on the overall fit, consistent with the requirement statuses."
    )


class JobMatch(MatchAnalysis):
    """The match result the API returns: the LLM's analysis plus a percentage and negatives computed from it."""

    negatives: list[str] = Field(
        ...,
        description="Gaps for this role: every requirement that is partly met or missing, must-haves first.",
    )
    match_percentage: int = Field(
        ...,
        ge=0,
        le=100,
        description="Weighted share of requirements the resume meets (must-haves count double, partial counts half).",
    )

    @classmethod
    def from_analysis(cls, analysis: MatchAnalysis) -> "JobMatch":
        return cls(
            **analysis.model_dump(),
            match_percentage=match_percentage(analysis.requirements),
            negatives=negatives(analysis.requirements),
        )


def match_percentage(requirements: list[Requirement]) -> int:
    """Score requirements deterministically, so the same assessment always gives the same number."""
    total = sum(IMPORTANCE_WEIGHT[r.importance] for r in requirements)
    if total == 0:
        return 0
    earned = sum(IMPORTANCE_WEIGHT[r.importance] * STATUS_SCORE[r.status] for r in requirements)
    return round(100 * earned / total)


def negatives(requirements: list[Requirement]) -> list[str]:
    """Gaps taken straight from the requirement statuses, so they never contradict them."""
    gaps = [r for r in requirements if r.status != "met"]
    gaps.sort(key=lambda r: (r.importance != "must_have", r.status != "missing"))
    label = {"partial": "partly met", "missing": "missing"}

    def detail(r: Requirement) -> str:
        # The LLM sometimes writes just "Missing"; say something useful instead.
        return r.evidence if len(r.evidence.strip()) > 20 else "not shown in the resume."

    return [
        f"{r.requirement} ({'must-have' if r.importance == 'must_have' else 'nice-to-have'}, "
        f"{label[r.status]}): {detail(r)}"
        for r in gaps
    ]

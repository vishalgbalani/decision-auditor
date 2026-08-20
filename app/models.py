from typing import List, Literal, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------

class AuditRequest(BaseModel):
    decision: str
    context: str = ""
    rules: str = ""
    mode: Literal["guided", "freeform"] = "guided"
    context_from_csv: str = ""
    problem_statement: str = ""


# ---------------------------------------------------------------------------
# Component 1: Trust Boundaries
# ---------------------------------------------------------------------------

class RuleCheck(BaseModel):
    rule: str
    status: Literal["PASS", "FAIL", "INSUFFICIENT DATA"]
    explanation: str


class TrustBoundaryResult(BaseModel):
    rule_checks: List[RuleCheck]
    gaps_flagged: List[str] = Field(
        default_factory=list,
        description="Implicit rules that should exist but don't.",
    )
    overall_status: str  # e.g. "All rules pass", "2 violations found"


# ---------------------------------------------------------------------------
# Component 2: Judgment Audit
# ---------------------------------------------------------------------------

class JudgmentDimension(BaseModel):
    dimension: str
    score: int  # 1-5
    reasoning: str
    evidence: str


class JudgmentRun(BaseModel):
    run_number: int
    dimensions: List[JudgmentDimension]


class DimensionAverage(BaseModel):
    dimension: str
    average: float
    variance: float
    scores_by_run: List[int]


class JudgmentAuditResult(BaseModel):
    runs: List[JudgmentRun]
    dimension_averages: List[DimensionAverage]
    overall_average: float
    strongest: str
    weakest: str
    consistency: str  # "Consistent", "Acceptable", "Unreliable"


# ---------------------------------------------------------------------------
# Component 3: Autonomy Assessment
# ---------------------------------------------------------------------------

class AutonomyFactor(BaseModel):
    factor: str  # "Reversibility", "Blast Radius", "Precedent", "Stakeholder Impact"
    assessment: Literal["Supports autonomy", "Needs oversight", "Requires approval"]
    reasoning: str


class AutonomyResult(BaseModel):
    factors: List[AutonomyFactor]
    recommended_level: Literal["L1", "L2", "L3", "L4"]
    level_name: str  # "Act independently", "Act and notify", etc.
    overall_recommendation: str
    specific_recommendation: str  # "Recommend: ... Wait for: ... Requires: ..."


# ---------------------------------------------------------------------------
# Component 4: Confidence Check
# ---------------------------------------------------------------------------

class ConfidenceResult(BaseModel):
    data_quality: Literal["Strong", "Moderate", "Weak"]
    data_quality_details: str
    decision_certainty: Literal["High", "Medium", "Low"]
    decision_certainty_details: str
    alignment: Literal["Aligned", "Mismatch Detected", "Under-Leveraged"]
    mismatch_explanation: str = ""  # empty if aligned
    recommendation: str
    combined_explanation: str  # 2-3 sentence plain-English synthesis connecting all three ratings


# ---------------------------------------------------------------------------
# Freeform parsing helper
# ---------------------------------------------------------------------------

class ParsedInput(BaseModel):
    decision: str
    context: str
    rules: str


# ---------------------------------------------------------------------------
# TL;DR Verdict — synthesized from all four components, with any
# cross-component contradictions flagged and resolved.
# ---------------------------------------------------------------------------

class Verdict(BaseModel):
    label: Literal["GO", "CONDITIONAL GO", "NO-GO"]
    headline: str  # one-sentence decision, e.g. "Proceed — decision is supported by data and complies with all rules."
    reasoning: str  # 1-2 sentence reasoning
    consistency_notes: List[str] = Field(default_factory=list)  # contradictions found across components and how they were resolved


# ---------------------------------------------------------------------------
# Full audit result
# ---------------------------------------------------------------------------

class AuditResult(BaseModel):
    session_id: str
    decision_preview: str  # first 100 chars of decision
    trust_boundaries: TrustBoundaryResult
    judgment_audit: JudgmentAuditResult
    autonomy: AutonomyResult
    confidence: ConfidenceResult
    verdict: Verdict

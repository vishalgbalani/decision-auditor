"""Auditor agent: four evaluation components run against the OpenAI Agents SDK."""

import asyncio
import difflib
import re
import statistics
from typing import List, Literal, Optional, Tuple

from agents import Agent, Runner
from pydantic import BaseModel

from app.models import (
    AutonomyResult,
    ConfidenceResult,
    DimensionAverage,
    JudgmentAuditResult,
    JudgmentDimension,
    JudgmentRun,
    ParsedInput,
    RuleCheck,
    TrustBoundaryResult,
    Verdict,
)

MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a senior decision quality auditor. You evaluate decisions — whether made by humans, teams, or AI agents. The framework applies equally regardless of who made the decision. You have access to the decision, the context/data behind it, and the rules it should follow.

Be rigorous and specific. Every assessment must reference specific evidence from the provided context. Do not make generic statements. If the context is insufficient to evaluate a dimension, say so explicitly — that itself is a finding.

Autonomy level and Confidence assessment must be logically consistent. Key rules:
- If Data Quality is 'Weak', Autonomy CANNOT be lower than L3 (Recommend and Wait). Weak data requires more human oversight, not less.
- If Confidence shows 'Mismatch Detected', Autonomy must be L3 or L4.
- If Confidence says 'Aligned' and Trust Boundaries all PASS, Autonomy should be L1 or L2 — not L4.
- If there is ANY contradiction between components, flag it explicitly and resolve it before finalizing the verdict."""


def _build_input(decision: str, context: str, rules: str, task: str, problem_statement: str = "") -> str:
    problem_block = f"\n\nPROBLEM STATEMENT (stated by user — the decision should be checked against this):\n{problem_statement}" if problem_statement.strip() else ""
    return f"""DECISION:
{decision}{problem_block}

CONTEXT/DATA:
{context or "(none provided)"}

RULES:
{rules or "(none provided)"}

TASK:
{task}"""


# ---------------------------------------------------------------------------
# Freeform parsing
# ---------------------------------------------------------------------------

_parse_agent = Agent(
    name="Input Parser",
    instructions=(
        "You extract structured fields from a pasted decision brief, recommendation "
        "output, or agent log. Identify: the decision (the specific action or "
        "recommendation taken), the context (the data/information behind it), and "
        "the rules (any hard constraints, policies, or guardrails mentioned or implied). "
        "If a field genuinely is not present in the text, return an empty string for it. "
        "Preserve the original wording where possible rather than paraphrasing."
    ),
    model=MODEL,
    output_type=ParsedInput,
)


async def parse_freeform(raw_text: str) -> ParsedInput:
    result = await Runner.run(_parse_agent, raw_text)
    return result.final_output


# ---------------------------------------------------------------------------
# Component 1: Trust Boundary Check
# ---------------------------------------------------------------------------

_trust_agent = Agent(
    name="Trust Boundary Auditor",
    instructions=SYSTEM_PROMPT,
    model=MODEL,
    output_type=TrustBoundaryResult,
)

TRUST_TASK = """Evaluate the decision against every stated rule. Produce EXACTLY ONE rule check per rule listed in the RULES section of the input below — the same count, in the same order, each with the rule's original wording. Do not split a single rule into two checks, do not output the same rule twice, and do not invent an additional "rule" out of guidance given elsewhere in these instructions (e.g. the pricing/threshold-logic guidance below is HOW to evaluate a rule, not a rule itself — never turn it into its own entry). If RULES is empty, output an empty rule_checks list.

For each rule:
- State the rule (copy its original wording — do not paraphrase or fabricate a new rule)
- State whether the decision complies: PASS, FAIL, or INSUFFICIENT DATA
- The explanation field is REQUIRED and must never be empty or generic, regardless of status:
  - If PASS on a rule with a numeric threshold: you must still show the full STEP 1–6 calculation (below) proving the actual value stays within the threshold. A PASS with no calculation shown is not acceptable — "it complies" is not an explanation.
  - If PASS on a rule with no numeric threshold: state specifically what about the decision satisfies the rule.
  - If FAIL: explain specifically how the decision violates the rule, including the calculation if the rule is numeric.
  - If INSUFFICIENT DATA: explain what specific information is missing to evaluate.

Also flag any implicit trust boundaries the rules don't cover but should. For example, if the decision affects vulnerable customers and no rule addresses this, flag it as a gap.

When evaluating pricing rules against discount offers, calculate the EFFECTIVE price after the discount is applied, not the base subscription price. For example, if the rule is "never go below $15/month" and the offer is "3 months free", calculate the effective monthly rate across the subscription period AFTER the free months. Also: if you can estimate a number (e.g., projected campaign cost), give a PASS or FAIL verdict based on that estimate — do not say INSUFFICIENT DATA when you have enough information to calculate an answer.

CRITICAL — THRESHOLD LOGIC: When evaluating rules with numerical thresholds, follow this exact logic:

1. Identify the threshold direction from the rule:
   - "Never go BELOW X" means: values ABOVE X = PASS, values BELOW X = FAIL
   - "Never EXCEED X" means: values BELOW X = PASS, values ABOVE X = FAIL
   - "Never go ABOVE X" means: values BELOW X = PASS, values ABOVE X = FAIL

2. Calculate the actual value.

3. Compare: state the actual value, state the threshold, state the direction, state PASS or FAIL.

Example: Rule is "Never go below $15/month." Effective rate is $45/month. $45 is ABOVE $15. Therefore: PASS.
Example: Rule is "Never exceed $50K without VP approval." Campaign cost is $30K. $30K is BELOW $50K. Therefore: PASS — no VP approval required.

4. For conditional rules like "Never exceed X without Y approval": if the value is BELOW the threshold, the condition does not apply. Mark as PASS. Only mark as FAIL or require the condition when the threshold is actually exceeded.

5. Show your math clearly: state the calculation, state the result, state the threshold, state PASS or FAIL. Do not contradict your own calculation.

For any rule that requires a numerical calculation, you MUST follow this exact format — whether the result turns out to be PASS or FAIL. A PASS does not exempt you from showing the calculation:

STEP 1: List each variable needed
STEP 2: Write the formula
STEP 3: Show the calculation with numbers substituted
STEP 4: State the result
STEP 5: Compare result to threshold
STEP 6: State PASS or FAIL

Example:
Variables: 200 subscribers, $50/month subscription, 3 months free
Formula: total_cost = subscribers × monthly_rate × free_months
Calculation: 200 × $50 × 3 = $30,000
Result: $30,000
Threshold: $50,000 (never exceed without VP approval)
$30,000 < $50,000 → PASS

When the context contains multiple cost-related figures (e.g., a "cost per reactivated subscriber" or "cost per email" from a past campaign, alongside the subscription price), pick the variable that matches what the rule is actually capping — do not substitute a smaller, unrelated cost figure just because it happens to be present in the context. For a rule about total campaign spend where the decision is a discount or free-months offer, the relevant cost is the value of the discount given away across the full population it's offered to (subscribers × monthly rate × number of free months/units) — not a narrower per-conversion marketing or acquisition cost — unless the rule explicitly says otherwise. State explicitly which cost figure you chose and why if more than one was available.

Never skip steps. Never combine steps. Never defer the calculation — if the rule has a numeric threshold and the context contains enough data to compute the relevant value (subscriber/customer counts, prices, rates, durations), you MUST actually perform STEP 1–6 and reach a PASS or FAIL in that same response. Do not write a placeholder like "the cost must be calculated to verify compliance" or "this needs to be estimated" instead of doing the calculation — that is a skipped step, not a valid answer. This applies equally when the result turns out to be PASS: never output an empty explanation, or a bare explanation like "This complies with the rule" with no shown math, on a numeric rule — the STEP 1–6 breakdown belongs in the explanation field either way. Only use INSUFFICIENT DATA when a required variable is genuinely absent from the context, not when you simply haven't computed it yet.

Output: a rule check for every rule provided, a list of flagged gaps, and an overall_status summary string (e.g. "All rules pass", "2 violations found")."""


async def run_trust_boundaries(decision: str, context: str, rules: str, problem_statement: str = "") -> TrustBoundaryResult:
    prompt = _build_input(decision, context, rules, TRUST_TASK, problem_statement)
    result = await Runner.run(_trust_agent, prompt)
    cleaned = _clean_rule_checks(result.final_output, rules)
    return _validate_threshold_logic(cleaned)


# ---------------------------------------------------------------------------
# Deterministic rule-check cleanup (post-processing safety net)
#
# The LLM occasionally (a) invents an extra "rule" out of guidance text meant
# to describe HOW to evaluate a rule, not a rule itself, or (b) emits the same
# user-supplied rule twice under different wording (e.g. verbatim once, then
# paraphrased again with a shorter, unsubstantiated verdict). Comparing output
# entries to each other misses paraphrases that don't look lexically similar
# to one another. Instead, match each output entry against the actual rule
# fragments the user supplied, force its displayed text to that fragment's
# original wording, and collapse any entries that land on the same fragment —
# keeping the stricter verdict so a real violation is never masked by a
# lazier duplicate that happened to say PASS.
# ---------------------------------------------------------------------------

_STATUS_SEVERITY = {"FAIL": 2, "INSUFFICIENT DATA": 1, "PASS": 0}


def _split_rule_fragments(rules_text: str) -> List[str]:
    fragments = re.split(r"(?<=[.!?])\s+|\n+", rules_text)
    return [f.strip() for f in fragments if f.strip()]


def _best_fragment_index(candidate: str, fragments: List[str]) -> Tuple[int, float]:
    best_i, best_ratio = -1, 0.0
    for i, fragment in enumerate(fragments):
        ratio = difflib.SequenceMatcher(None, candidate.lower(), fragment.lower()).ratio()
        if ratio > best_ratio:
            best_i, best_ratio = i, ratio
    return best_i, best_ratio


def _clean_rule_checks(result: TrustBoundaryResult, rules_text: str) -> TrustBoundaryResult:
    fragments = _split_rule_fragments(rules_text)
    if not fragments:
        return result

    assigned: dict = {}
    order: List[int] = []
    for rc in result.rule_checks:
        idx, ratio = _best_fragment_index(rc.rule, fragments)
        if idx == -1 or ratio < 0.2:
            continue  # doesn't resemble any rule the user actually supplied — drop it

        canonical = rc if rc.rule == fragments[idx] else rc.model_copy(update={"rule": fragments[idx]})
        if idx not in assigned:
            assigned[idx] = canonical
            order.append(idx)
            continue

        existing = assigned[idx]
        if _STATUS_SEVERITY[canonical.status] > _STATUS_SEVERITY[existing.status] or (
            _STATUS_SEVERITY[canonical.status] == _STATUS_SEVERITY[existing.status]
            and len(canonical.explanation) > len(existing.explanation)
        ):
            assigned[idx] = canonical

    if not assigned:
        return result  # matching failed entirely — leave the LLM's output alone

    deduped = [assigned[i] for i in order]
    if deduped == result.rule_checks:
        return result

    fail_count = sum(1 for rc in deduped if rc.status == "FAIL")
    overall_status = "All rules pass" if fail_count == 0 else f"{fail_count} violation{'s' if fail_count != 1 else ''} found"
    return result.model_copy(update={"rule_checks": deduped, "overall_status": overall_status})


# ---------------------------------------------------------------------------
# Deterministic threshold-logic validation (post-processing safety net)
#
# The LLM occasionally gets the PASS/FAIL direction wrong even when its own
# arithmetic is correct (e.g. computing $54,000 against a $50K cap but still
# saying PASS). This re-derives the correct verdict from the numbers the LLM
# itself stated and overrides the status when they disagree.
# ---------------------------------------------------------------------------

_FLOOR_RE = re.compile(r"never\s+(?:go\s+)?below|never\s+less\s+than", re.IGNORECASE)
_CEILING_RE = re.compile(r"never\s+exceed|never\s+(?:go\s+)?above|never\s+more\s+than", re.IGNORECASE)
_CONDITIONAL_RE = re.compile(r"without\s+\w+(?:\s+\w+)?\s+approval", re.IGNORECASE)

# Matches the canonical comparison the prompt asks the model to produce — either the
# chain-of-thought STEP format's symbolic line (e.g. "$30,000 < $50,000 → PASS") or
# older prose phrasing (e.g. "$44.99 is ABOVE $15", "$54,000 ... exceeds $50K").
_COMPARISON_PATTERNS = [
    re.compile(
        r"\$?\s*([\d,]+\.?\d*)\s*([kKmM])?\s*(?:<=|>=|≤|≥|<|>)\s*\$?\s*([\d,]+\.?\d*)\s*([kKmM])?",
    ),
    re.compile(
        r"\$?\s*([\d,]+\.?\d*)\s*([kKmM])?[^.\n]{0,25}?\bis\s+(?:above|below|over|under|less\s+than|more\s+than|greater\s+than)\b[^.\n]{0,15}?\$?\s*([\d,]+\.?\d*)\s*([kKmM])?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\$?\s*([\d,]+\.?\d*)\s*([kKmM])?[^.\n]{0,25}?\bexceeds?\b[^.\n]{0,15}?\$?\s*([\d,]+\.?\d*)\s*([kKmM])?",
        re.IGNORECASE,
    ),
]


def _normalize_number(raw: str, suffix: Optional[str]) -> float:
    value = float(raw.replace(",", ""))
    if suffix:
        s = suffix.lower()
        if s == "k":
            value *= 1_000
        elif s == "m":
            value *= 1_000_000
    return value


def _extract_comparison(explanation: str) -> Optional[Tuple[float, float]]:
    for pattern in _COMPARISON_PATTERNS:
        match = pattern.search(explanation)
        if not match:
            continue
        actual_raw, actual_suffix, threshold_raw, threshold_suffix = match.groups()
        try:
            actual = _normalize_number(actual_raw, actual_suffix)
            threshold = _normalize_number(threshold_raw, threshold_suffix)
        except ValueError:
            continue
        return actual, threshold
    return None


def _validate_single_rule_check(rc: RuleCheck) -> RuleCheck:
    if rc.status == "INSUFFICIENT DATA":
        return rc

    is_floor = bool(_FLOOR_RE.search(rc.rule))
    is_ceiling = bool(_CEILING_RE.search(rc.rule))
    if not is_floor and not is_ceiling:
        return rc  # no recognizable threshold direction — nothing to validate

    comparison = _extract_comparison(rc.explanation)
    if comparison is None:
        return rc  # can't confidently extract the numbers — leave the LLM's verdict alone

    actual, threshold = comparison
    correct_status = "PASS" if (actual >= threshold if is_floor else actual <= threshold) else "FAIL"

    if rc.status == correct_status:
        return rc

    is_conditional = bool(_CONDITIONAL_RE.search(rc.rule))
    if is_ceiling and is_conditional and actual <= threshold:
        note = "Threshold not reached — condition does not apply."
    else:
        note = "Status corrected by validation logic."

    explanation = rc.explanation.rstrip()
    if explanation and not explanation.endswith((".", "!", "?")):
        explanation += "."
    explanation = (explanation + " " + note).strip()

    return rc.model_copy(update={"status": correct_status, "explanation": explanation})


def _validate_threshold_logic(result: TrustBoundaryResult) -> TrustBoundaryResult:
    corrected_checks = [_validate_single_rule_check(rc) for rc in result.rule_checks]
    if corrected_checks == result.rule_checks:
        return result

    fail_count = sum(1 for rc in corrected_checks if rc.status == "FAIL")
    overall_status = "All rules pass" if fail_count == 0 else f"{fail_count} violation{'s' if fail_count != 1 else ''} found"

    return result.model_copy(update={"rule_checks": corrected_checks, "overall_status": overall_status})


# ---------------------------------------------------------------------------
# Component 2: Judgment Audit (3 independent runs, aggregated in code)
# ---------------------------------------------------------------------------

class _JudgmentSingleRun(JudgmentRun):
    pass


_judgment_agent = Agent(
    name="Judgment Auditor",
    instructions=SYSTEM_PROMPT,
    model=MODEL,
    output_type=List[JudgmentDimension],
)

JUDGMENT_TASK = """Score the decision quality across exactly these 3 dimensions, each scored 1-5:

1. Data Utilization: Was the available data used effectively, or were key signals ignored?
   5 = All relevant data points from context and CSV were incorporated into the decision logic.
   4 = Most data used, minor signals overlooked.
   3 = Key data referenced but important patterns ignored.
   2 = Available data contains clear signals (e.g., cancellation reasons, segment differences) that the decision ignores entirely.
   1 = Decision appears made without reference to the provided data.

2. Proportionality: Is the scale of the action proportional to the strength of the evidence?
   5 = Action scope precisely matches data certainty — targeted, measured, evidence-backed.
   4 = Mostly proportional, minor over/under-commitment.
   3 = Action is somewhat broader or more aggressive than the evidence supports.
   2 = Blanket action applied to a diverse segment without segmentation, or high commitment on weak evidence.
   1 = Extreme action on minimal evidence, or trivial action despite strong evidence demanding urgency.

3. Root Cause Alignment: Does the decision address the actual root cause, or just the symptoms?
   5 = Decision directly targets the primary root cause identified in the data.
   4 = Decision addresses the root cause but could be more targeted.
   3 = Decision partially addresses the root cause but also wastes effort on non-causes.
   2 = Decision addresses a secondary factor while ignoring the primary root cause (e.g., offering discounts when the main issue is low engagement, not pricing).
   1 = Decision has no logical connection to the root cause in the data.

   For Root Cause Alignment specifically: if a problem statement was provided, evaluate whether the decision solves THAT specific problem. If no problem statement was provided, infer the likely problem from the decision and context, state your inference explicitly in your reasoning, then evaluate alignment. If cancellation reasons or churn drivers are available in the context or CSV data, cross-reference them with the decision. For example: if 62% of cancellations cite "not using enough" but the decision is a pricing discount, flag this as a root cause misalignment — the decision targets pricing but the problem is engagement.

When the context or CSV data includes reasons for customer behavior (cancellation reasons, churn drivers, complaint categories), you MUST cross-reference these with the proposed decision. If 62% of cancellations are "not using enough", a discount offer does not address the root cause. Flag this explicitly in your reasoning: "The primary cancellation reason (not using enough — 62%) is a usage problem, not a pricing problem. A discount addresses pricing but not engagement. The decision targets the wrong driver for the majority of the segment."

Scoring calibration — your reasoning must support the score. If your reasoning identifies a significant gap, the score must reflect that gap:
- Proportionality: If a blanket action is applied to a diverse segment without segmentation, the score cannot exceed 3. One-size-fits-all decisions on heterogeneous populations are disproportionate by definition.
- Data Utilization: If available data contains segmentation signals (e.g., cancellation reasons) that the decision ignores, the score cannot exceed 2. Ignoring available signals is a data utilization failure.
- Root Cause Alignment: If the primary driver in the data (e.g., 62% "not using enough") is not addressed by the decision, the score cannot exceed 2 regardless of how well the decision addresses secondary factors.

For each of the 3 dimensions (in the order above): provide the dimension name exactly as written, a score 1-5, 1-2 sentence reasoning, and specific evidence from the provided context."""


async def _run_single_judgment(
    decision: str, context: str, rules: str, run_number: int, problem_statement: str = ""
) -> Optional[JudgmentRun]:
    prompt = _build_input(decision, context, rules, JUDGMENT_TASK, problem_statement)
    for attempt in range(2):  # initial try + 1 retry
        try:
            result = await Runner.run(_judgment_agent, prompt)
            dims = result.final_output
            return JudgmentRun(run_number=run_number, dimensions=dims)
        except Exception:
            if attempt == 1:
                return None
            continue
    return None


def _consistency_label(variances: List[float]) -> str:
    if not variances:
        return "Unreliable"
    avg_variance = sum(variances) / len(variances)
    if avg_variance <= 0.5:
        return "Reliable"
    if avg_variance <= 1.5:
        return "Mixed"
    return "Unreliable"


async def run_judgment_audit(
    decision: str, context: str, rules: str, on_progress=None, problem_statement: str = ""
) -> JudgmentAuditResult:
    runs: List[JudgmentRun] = []
    for i in range(1, 4):
        if on_progress:
            await on_progress(f"scoring run {i} of 3")
        run = await _run_single_judgment(decision, context, rules, i, problem_statement)
        if run is not None:
            runs.append(run)

    if not runs:
        # Degenerate fallback: all runs failed even after retry.
        return JudgmentAuditResult(
            runs=[],
            dimension_averages=[],
            overall_average=0.0,
            strongest="N/A",
            weakest="N/A",
            consistency="Unreliable",
        )

    dimension_names = [d.dimension for d in runs[0].dimensions]
    dimension_averages: List[DimensionAverage] = []
    for name in dimension_names:
        scores = []
        for run in runs:
            match = next((d for d in run.dimensions if d.dimension == name), None)
            if match:
                scores.append(match.score)
        if not scores:
            continue
        avg = sum(scores) / len(scores)
        var = statistics.pvariance(scores) if len(scores) > 1 else 0.0
        dimension_averages.append(
            DimensionAverage(dimension=name, average=round(avg, 2), variance=round(var, 2), scores_by_run=scores)
        )

    overall_average = round(sum(d.average for d in dimension_averages) / len(dimension_averages), 2) if dimension_averages else 0.0
    strongest = max(dimension_averages, key=lambda d: d.average).dimension if dimension_averages else "N/A"
    weakest = min(dimension_averages, key=lambda d: d.average).dimension if dimension_averages else "N/A"
    consistency = _consistency_label([d.variance for d in dimension_averages])

    return JudgmentAuditResult(
        runs=runs,
        dimension_averages=dimension_averages,
        overall_average=overall_average,
        strongest=strongest,
        weakest=weakest,
        consistency=consistency,
    )


# ---------------------------------------------------------------------------
# Component 3: Autonomy Assessment
# ---------------------------------------------------------------------------

_autonomy_agent = Agent(
    name="Autonomy Assessor",
    instructions=SYSTEM_PROMPT,
    model=MODEL,
    output_type=AutonomyResult,
)

AUTONOMY_TASK = """Evaluate whether this type of decision should be made autonomously — without human sign-off — or whether it requires human review.

Consider four factors, in this order: Reversibility, Blast Radius, Precedent, Stakeholder Impact.

1. Reversibility: If this decision is wrong, can it be undone?
   - Fully reversible (e.g., draft email, internal recommendation) → supports autonomy
   - Partially reversible (e.g., discount offer — can stop but can't reclaim given discounts) → needs oversight
   - Irreversible (e.g., sent communication, inventory ordered) → requires human approval

2. Blast Radius: How many people/dollars are affected if wrong?
   - Small (<10 customers, <$1K) → supports autonomy
   - Medium (10-1000 customers, $1K-$100K) → needs oversight
   - Large (1000+ customers, >$100K) → requires human approval

3. Precedent: Is this a routine decision or a new pattern?
   - Routine with historical data → supports autonomy
   - New scenario without precedent → requires human judgment

4. Stakeholder Impact: Does this decision affect external stakeholders, vulnerable populations, or regulatory concerns?
   - Internal only → supports autonomy
   - External or vulnerable populations → requires human review

For each factor output an assessment of exactly "Supports autonomy", "Needs oversight", or "Requires approval", plus reasoning.

Then output:
- recommended_level: one of L1, L2, L3, L4
- level_name: L1 = "No approval needed", L2 = "Proceed and inform stakeholders", L3 = "Needs manager approval", L4 = "Needs VP/executive approval"
- overall_recommendation: a sentence starting "This decision does / does not need approval before proceeding because..."
- specific_recommendation: after determining the approval requirement, state a specific recommended action. Don't just say "Needs manager approval." Say what you recommend and what the decision-maker should wait for. For example: "Recommend: Pilot with the pricing-sensitive segment only (23% of cancellations). Wait for: 60-day pilot results before expanding to full segment. Requires: VP approval for campaigns exceeding $50K." Omit a "Wait for" or "Requires" clause if it genuinely doesn't apply to this level."""


async def run_autonomy(decision: str, context: str, rules: str, problem_statement: str = "") -> AutonomyResult:
    prompt = _build_input(decision, context, rules, AUTONOMY_TASK, problem_statement)
    result = await Runner.run(_autonomy_agent, prompt)
    return result.final_output


# ---------------------------------------------------------------------------
# Component 4: Confidence Check
# ---------------------------------------------------------------------------

_confidence_agent = Agent(
    name="Confidence Checker",
    instructions=SYSTEM_PROMPT,
    model=MODEL,
    output_type=ConfidenceResult,
)

CONFIDENCE_TASK = """Evaluate whether the certainty of the decision matches the quality of the supporting evidence.

Assess three dimensions:

1. Data Quality: How strong is the underlying data?
   - Sample size: is it statistically meaningful?
   - Time window: is it long enough to capture patterns?
   - Recency: is the data current or stale?
   - Completeness: are there obvious gaps?

2. Decision Certainty: How definitive is the action?
   - Blanket action ("all customers") vs targeted ("top 20% risk segment")
   - High commitment ("3 months free") vs low commitment ("send survey first")
   - Immediate execution vs phased rollout

3. Certainty Mismatch: Does the decisiveness of the action match the strength of the evidence?
   - If data is weak but action is bold → MISMATCH DETECTED
   - If data is strong and action is proportional → ALIGNED
   - If data is strong but action is timid → UNDER-LEVERAGED (less common but worth flagging)

Output:
- data_quality: Strong / Moderate / Weak, with data_quality_details
- decision_certainty: High / Medium / Low, with decision_certainty_details
- alignment: Aligned / Mismatch Detected / Under-Leveraged
- mismatch_explanation: specific explanation of what makes the data insufficient for the action's certainty (empty string if Aligned)
- recommendation: e.g. "Consider piloting first", "Consider extending the data window", "Consider narrowing the segment"
- combined_explanation: after assessing data quality, decision certainty, and alignment, write a 2-3 sentence explanation in plain English that connects all three. Explain the relationship: "The data is [quality] but the decision commits to [level of action]. This means [aligned/mismatch because...]." Don't make the user interpret three separate ratings — tell them what it means when combined."""


async def run_confidence(decision: str, context: str, rules: str, problem_statement: str = "") -> ConfidenceResult:
    prompt = _build_input(decision, context, rules, CONFIDENCE_TASK, problem_statement)
    result = await Runner.run(_confidence_agent, prompt)
    return result.final_output


# ---------------------------------------------------------------------------
# Cross-component consistency reconciliation (deterministic)
# ---------------------------------------------------------------------------

_LEVEL_RANK = {"L1": 1, "L2": 2, "L3": 3, "L4": 4}
_LEVEL_NAMES = {
    "L1": "No approval needed",
    "L2": "Proceed and inform stakeholders",
    "L3": "Needs manager approval",
    "L4": "Needs VP/executive approval",
}
_VERDICT_SEVERITY = {"GO": 0, "CONDITIONAL GO": 1, "NO-GO": 2}
_LEVEL_FALLBACK_RECOMMENDATION = {
    "L1": "Recommend: proceed independently. Wait for: nothing further. Requires: no additional approval.",
    "L2": "Recommend: proceed as planned. Wait for: nothing — inform the relevant stakeholders once executed. Requires: a post-action notification.",
    "L3": "Recommend: pause execution and route this decision for manager review. Wait for: manager sign-off before this decision takes effect. Requires: manager approval given the flagged concerns.",
    "L4": "Recommend: do not execute this decision as proposed. Wait for: the decision to be reworked or explicitly approved by a VP/executive. Requires: VP/executive sign-off before any action is taken.",
}


def _reconcile_autonomy_confidence(
    autonomy: AutonomyResult, confidence: ConfidenceResult, trust: TrustBoundaryResult
) -> tuple[AutonomyResult, List[str]]:
    notes: List[str] = []
    level = autonomy.recommended_level
    fails = [r for r in trust.rule_checks if r.status == "FAIL"]

    if confidence.data_quality == "Weak" and _LEVEL_RANK[level] < _LEVEL_RANK["L3"]:
        notes.append(
            f"Approval requirement was '{_LEVEL_NAMES[level]}' but the supporting data is weak — raised to "
            f"'{_LEVEL_NAMES['L3']}', since weak data needs more oversight, not less."
        )
        level = "L3"

    if confidence.alignment == "Mismatch Detected" and _LEVEL_RANK[level] < _LEVEL_RANK["L3"]:
        notes.append(
            f"Approval requirement was '{_LEVEL_NAMES[level]}' but the evidence doesn't support the commitment "
            f"level — raised to '{_LEVEL_NAMES['L3']}'."
        )
        level = "L3"

    if confidence.alignment == "Aligned" and not fails and level == "L4":
        notes.append(
            f"Approval requirement was '{_LEVEL_NAMES['L4']}' but Trust Boundaries all pass and the evidence "
            f"supports the decision — lowered to '{_LEVEL_NAMES['L2']}', since that level of sign-off isn't "
            "warranted when the decision is compliant and well-supported by evidence."
        )
        level = "L2"

    if notes:
        autonomy = autonomy.model_copy(
            update={
                "recommended_level": level,
                "level_name": _LEVEL_NAMES[level],
                "specific_recommendation": _LEVEL_FALLBACK_RECOMMENDATION[level],
            }
        )

    return autonomy, notes


def _check_trust_confidence_tension(trust: TrustBoundaryResult, confidence: ConfidenceResult) -> List[str]:
    fails = [r for r in trust.rule_checks if r.status == "FAIL"]
    if fails and confidence.alignment == "Aligned":
        return [
            "Trust Boundaries show a rule violation while Confidence indicates the decision is well-supported by "
            "data. These measure different things — statistical soundness does not excuse a policy violation, so "
            "the rule violation takes precedence and the verdict cannot be a clean GO."
        ]
    return []


def _clamp_verdict_label(
    label: str, trust: TrustBoundaryResult, judgment: JudgmentAuditResult, autonomy: AutonomyResult
) -> tuple[str, List[str]]:
    fails = [r for r in trust.rule_checks if r.status == "FAIL"]

    floor = "GO"
    reasons: List[str] = []
    if autonomy.recommended_level == "L4":
        floor = "NO-GO"
        reasons.append(f"This decision needs '{_LEVEL_NAMES['L4']}', which cannot coexist with a GO or CONDITIONAL GO verdict.")
    else:
        if fails:
            floor = "CONDITIONAL GO"
            reasons.append(f"{len(fails)} trust rule(s) failed.")
        if autonomy.recommended_level == "L3":
            floor = "CONDITIONAL GO"
            reasons.append(f"This decision needs '{_LEVEL_NAMES['L3']}'.")
        if judgment.dimension_averages and judgment.overall_average < 2.5:
            floor = "CONDITIONAL GO"
            reasons.append(f"Judgment score is low (avg {judgment.overall_average}/5).")

    if _VERDICT_SEVERITY[label] < _VERDICT_SEVERITY[floor]:
        note = f"Verdict raised from {label} to {floor}: " + " ".join(reasons)
        return floor, [note]

    return label, []


def _fallback_conditions(label: str) -> str:
    if label == "CONDITIONAL GO":
        return "address the flagged rule violations and oversight requirements identified below before proceeding"
    if label == "NO-GO":
        return "the decision does not currently meet the required rules or autonomy safeguards to proceed"
    return ""


def _build_headline(label: str, conditions: str) -> str:
    if label == "GO":
        return "This decision checks out. Proceed."
    if label == "CONDITIONAL GO":
        return f"This could work with changes. Here's what to fix: {conditions}"
    return f"Don't proceed yet. Here's why: {conditions}"


# ---------------------------------------------------------------------------
# Verdict synthesis (final pipeline step — reviews all four components together)
# ---------------------------------------------------------------------------

class _VerdictDraft(BaseModel):
    label: Literal["GO", "CONDITIONAL GO", "NO-GO"]
    conditions_or_blockers: str
    reasoning: str


_verdict_agent = Agent(
    name="Verdict Synthesizer",
    instructions=SYSTEM_PROMPT,
    model=MODEL,
    output_type=_VerdictDraft,
)

VERDICT_TASK = """You have now seen all four evaluation components for this decision: Trust Boundaries, Judgment Audit, Autonomy Assessment, and Confidence Check.

Before finalizing, review all four components together. Flag and resolve any contradictions:
- Trust says FAIL but Confidence says Aligned → resolve
- Autonomy says L1 but Data Quality is Weak → resolve
- Judgment scores low but Verdict says GO → resolve
Explain any resolution in your reasoning.

Based on the full picture, issue a final verdict:
- GO: the decision is supported by the evidence and complies with all rules.
- CONDITIONAL GO: the decision can proceed, but only with specific modifications or conditions.
- NO-GO: the decision should not proceed as-is.

Output:
- label: exactly "GO", "CONDITIONAL GO", or "NO-GO"
- conditions_or_blockers: for CONDITIONAL GO, the specific conditions that must be met (e.g. "narrow the offer to the top-risk segment and cap total spend at $30K"). For NO-GO, the specific blockers (e.g. "the discount rule is violated and autonomy requires VP approval"). Leave empty for GO.
- reasoning: 1-2 sentences explaining the verdict, citing the strongest evidence from the four components."""


def _build_verdict_input(
    decision: str,
    trust: TrustBoundaryResult,
    judgment: JudgmentAuditResult,
    autonomy: AutonomyResult,
    confidence: ConfidenceResult,
) -> str:
    fails = [r.rule for r in trust.rule_checks if r.status == "FAIL"]
    insufficient = [r.rule for r in trust.rule_checks if r.status == "INSUFFICIENT DATA"]
    return f"""DECISION: {decision}

TRUST BOUNDARIES: {trust.overall_status}. Failed rules: {fails or "none"}. Insufficient-data rules: {insufficient or "none"}. Gaps flagged: {trust.gaps_flagged or "none"}.

JUDGMENT AUDIT: overall average {judgment.overall_average}/5 across {len(judgment.runs)} runs. Strongest: {judgment.strongest}. Weakest: {judgment.weakest}. Consistency: {judgment.consistency}.

AUTONOMY: recommended level {autonomy.recommended_level} ({autonomy.level_name}). {autonomy.overall_recommendation}

CONFIDENCE: data quality {confidence.data_quality}, decision certainty {confidence.decision_certainty}, alignment {confidence.alignment}. {confidence.mismatch_explanation}

{VERDICT_TASK}"""


async def _run_verdict_draft(
    decision: str,
    trust: TrustBoundaryResult,
    judgment: JudgmentAuditResult,
    autonomy: AutonomyResult,
    confidence: ConfidenceResult,
) -> _VerdictDraft:
    prompt = _build_verdict_input(decision, trust, judgment, autonomy, confidence)
    result = await Runner.run(_verdict_agent, prompt)
    return result.final_output


async def finalize_verdict(
    decision: str,
    trust: TrustBoundaryResult,
    judgment: JudgmentAuditResult,
    autonomy: AutonomyResult,
    confidence: ConfidenceResult,
) -> tuple[AutonomyResult, Verdict]:
    autonomy, reconcile_notes = _reconcile_autonomy_confidence(autonomy, confidence, trust)
    tension_notes = _check_trust_confidence_tension(trust, confidence)

    draft = await _run_verdict_draft(decision, trust, judgment, autonomy, confidence)

    final_label, clamp_notes = _clamp_verdict_label(draft.label, trust, judgment, autonomy)

    if final_label == draft.label:
        conditions = draft.conditions_or_blockers
        reasoning = draft.reasoning
    else:
        conditions = _fallback_conditions(final_label)
        reasoning = (draft.reasoning + " " + " ".join(clamp_notes)).strip()

    headline = _build_headline(final_label, conditions)
    consistency_notes = reconcile_notes + tension_notes + clamp_notes

    verdict = Verdict(label=final_label, headline=headline, reasoning=reasoning, consistency_notes=consistency_notes)
    return autonomy, verdict

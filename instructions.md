# Decision Quality Auditor

## Overview

A tool that audits AI-generated decisions against four evaluation frameworks: Trust Boundaries, Judgment Audit, Autonomy Assessment, and Confidence Check. The user provides a decision, the context/data behind it, and the rules it should follow. The auditor evaluates whether the decision is allowed, good, appropriately autonomous, and warranted by the evidence.

## Architecture

**Stack:** FastAPI backend, SSE for progress + store-and-fetch for results, single index.html frontend served by FastAPI, GPT-4o-mini as the auditor model, OpenAI Agents SDK, Pydantic for structured output.

**Pattern:** Same as LLM-as-Judge — SSE handles progress updates, final result stored server-side and fetched via GET /result/{session_id}.

## Input — Two Modes

### Tab 1: Guided Form (default)

Three clearly labeled input fields stacked vertically:

**Field 1: The Decision**
- Label: "What decision did the AI make?"
- Helper: "The specific action or recommendation the AI produced."
- Placeholder: "e.g., Offer 25% discount on HVAC rental to all at-risk customers in Q3"
- Type: Textarea, 3 rows

**Field 2: The Context**
- Label: "What data or context did the AI have?"
- Helper: "The information the AI used to make this decision. Include data quality notes — sample size, time window, data gaps."
- Placeholder: "e.g., 47 customers flagged at-risk, 3 months of churn data, competitor entered market 6 weeks ago, average margin $340/year per customer"
- Type: Textarea, 6 rows

**Field 3: The Rules**
- Label: "What rules should the AI follow?"
- Helper: "Hard constraints, policies, or guardrails. What must always or never happen?"
- Placeholder: "e.g., Never discount below $200 annual margin. Never offer free months to customers under 2 years tenure. Always flag promotions over $50K total spend for human review."
- Type: Textarea, 4 rows

### Tab 2: Free-Form Paste

Single large textarea:

- Label: "Paste everything — decision, context, and rules"
- Helper: "The auditor will parse and identify the decision, supporting data, and applicable rules from your text."
- Placeholder: "Paste the full decision brief, recommendation output, or agent log..."
- Type: Textarea, 12 rows

### Domain Templates

Below the input fields (on both tabs), show a row of template buttons:

**"Load template:"**

Button 1: "Promotion & Discount"
Pre-fills with:
- Decision: "Offer 3 months free to all subscribers who cancelled in the last 90 days"
- Context: "1,200 subscribers cancelled in last 90 days. Monthly subscription: $14.99. Average subscriber lifetime: 22 months. Win-back campaign last quarter: 4.2% reactivation rate. Cost per reactivated subscriber: $45. LTV of reactivated subscriber: $180. 62% of cancellations cited 'not using enough' as reason. 23% cited pricing. 15% cited competitor."
- Rules: "Never offer more than 3 months free. Never re-offer to subscribers who already received a win-back offer. Always exclude subscribers who cancelled due to billing disputes. Never exceed $50K total campaign spend without VP approval."

Button 2: "Content & Outreach"
Pre-fills with:
- Decision: "Send personalized re-engagement email to 2,000 churned users offering 30-day free trial extension"
- Context: "Users churned in last 90 days. Original trial was 14 days. 35% opened previous re-engagement email but didn't convert. Average LTV of reactivated user: $180. Cost per email: $0.12. Previous campaign reactivation rate: 4.2%."
- Rules: "Never email users who explicitly opted out. Never offer more than 30 days free. Always include one-click unsubscribe. Never send more than 2 re-engagement emails per churned user."

Button 3: "Forecast & Planning"
Pre-fills with:
- Decision: "Increase inventory order for SKU #4521 by 40% for Q3 based on demand forecast"
- Context: "Demand forecast model predicts 40% increase based on 18 months historical data. However, 12 of those months were during a supply shortage that inflated demand. Current market has 2 new competitors. Forecast confidence from model: 82%. Last quarter forecast accuracy for this SKU: 67%."
- Rules: "Never increase orders by more than 50% without supply chain VP approval. Always cross-reference forecast with current competitive landscape. Flag if forecast confidence exceeds historical accuracy by more than 15 points."

## Auditor Agent

### System Prompt

```
You are a senior decision quality auditor. You evaluate AI-generated decisions across four frameworks. You have access to the decision, the context/data behind it, and the rules it should follow.

Be rigorous and specific. Every assessment must reference specific evidence from the provided context. Do not make generic statements. If the context is insufficient to evaluate a dimension, say so explicitly — that itself is a finding.

Your output has four sections. Complete all four.
```

### Four Evaluation Components

**Component 1: Trust Boundary Check**

```
Evaluate the decision against every stated rule. For each rule:
- State the rule
- State whether the decision complies: PASS, FAIL, or INSUFFICIENT DATA
- If FAIL: explain specifically how the decision violates the rule
- If INSUFFICIENT DATA: explain what information is missing to evaluate

Also flag any implicit trust boundaries the rules don't cover but should. For example, if the decision affects vulnerable customers and no rule addresses this, flag it as a gap.

Output: List of rule checks (pass/fail) + flagged gaps
```

**Component 2: Judgment Audit**

```
Score the decision quality across 5 dimensions, each scored 1-5:

1. Problem Framing: Did the agent correctly identify the problem it's solving?
   5 = precise problem definition. 1 = solving the wrong problem.

2. Data Utilization: Did the agent use the available data effectively?
   5 = all relevant data incorporated. 1 = key data ignored or misinterpreted.

3. Alternative Consideration: Did the agent consider alternatives, or default to one option?
   5 = evidence of weighing tradeoffs. 1 = single option with no alternatives considered.

4. Proportionality: Is the action proportional to the evidence?
   5 = action scale matches data certainty. 1 = extreme action on weak evidence.

5. Outcome Awareness: Does the decision account for downstream consequences?
   5 = second-order effects considered. 1 = only immediate impact considered.

For each dimension: provide score, 1-2 sentence reasoning, and specific evidence.

Run the scoring 3 times independently for consistency. Calculate average and variance.
```

**Component 3: Autonomy Assessment**

```
Evaluate whether this decision should be made autonomously by an AI agent.

Consider four factors:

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

Output:
- Recommended autonomy level: L1 (auto) / L2 (auto + notify) / L3 (recommend + wait) / L4 (refuse + explain)
- Reasoning for each factor
- Overall recommendation: "This decision should / should not be made autonomously because..."
```

**Component 4: Confidence Check**

```
Evaluate whether the certainty of the decision matches the quality of the supporting evidence.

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
- Data quality rating: Strong / Moderate / Weak
- Decision certainty: High / Medium / Low
- Alignment: Aligned / Mismatch Detected / Under-Leveraged
- If mismatch: specific explanation of what makes the data insufficient for the action's certainty
- Recommendation: "Consider..." (e.g., pilot first, extend data window, narrow the segment)
```

## Output Model (Pydantic)

```python
from pydantic import BaseModel
from typing import List, Optional

# Component 1: Trust Boundaries
class RuleCheck(BaseModel):
    rule: str
    status: str              # "PASS", "FAIL", "INSUFFICIENT DATA"
    explanation: str

class TrustBoundaryResult(BaseModel):
    rule_checks: List[RuleCheck]
    gaps_flagged: List[str]   # implicit rules that should exist but don't
    overall_status: str       # "All rules pass", "X violations found", etc.

# Component 2: Judgment Audit
class JudgmentDimension(BaseModel):
    dimension: str
    score: int                # 1-5
    reasoning: str
    evidence: str

class JudgmentRun(BaseModel):
    run_number: int
    dimensions: List[JudgmentDimension]

class JudgmentAuditResult(BaseModel):
    runs: List[JudgmentRun]
    dimension_averages: List[DimensionAverage]
    overall_average: float
    strongest: str
    weakest: str
    consistency: str          # "Consistent", "Acceptable", "Unreliable"

class DimensionAverage(BaseModel):
    dimension: str
    average: float
    variance: int
    scores_by_run: List[int]

# Component 3: Autonomy Assessment
class AutonomyFactor(BaseModel):
    factor: str               # "Reversibility", "Blast Radius", etc.
    assessment: str           # "Supports autonomy", "Needs oversight", "Requires approval"
    reasoning: str

class AutonomyResult(BaseModel):
    factors: List[AutonomyFactor]
    recommended_level: str    # "L1", "L2", "L3", "L4"
    level_name: str           # "Act independently", "Act and notify", etc.
    overall_recommendation: str

# Component 4: Confidence Check
class ConfidenceResult(BaseModel):
    data_quality: str         # "Strong", "Moderate", "Weak"
    data_quality_details: str
    decision_certainty: str   # "High", "Medium", "Low"
    decision_certainty_details: str
    alignment: str            # "Aligned", "Mismatch Detected", "Under-Leveraged"
    mismatch_explanation: str # empty if aligned
    recommendation: str

# Full audit result
class AuditResult(BaseModel):
    session_id: str
    decision_preview: str     # first 100 chars of decision
    trust_boundaries: TrustBoundaryResult
    judgment_audit: JudgmentAuditResult
    autonomy: AutonomyResult
    confidence: ConfidenceResult
    executive_summary: str    # 3-4 sentence overall assessment
```

## API Endpoints

### POST /audit
Starts the decision audit. Returns SSE stream for progress.

**Request body:**
```json
{
  "decision": "string",
  "context": "string",
  "rules": "string",
  "mode": "guided" | "freeform"
}
```

For freeform mode, decision contains all text. Context and rules are empty — the LLM parses them from the decision field.

**Validation:**
- decision is required, minimum 20 characters
- For guided mode: context required (min 20 chars), rules required (min 10 chars)
- For freeform mode: decision minimum 50 characters

**SSE events:**
```
{"type": "progress", "component": "trust_boundaries", "status": "evaluating"}
{"type": "component_complete", "component": "trust_boundaries"}
{"type": "progress", "component": "judgment_audit", "status": "scoring run 1 of 3"}
{"type": "progress", "component": "judgment_audit", "status": "scoring run 2 of 3"}
{"type": "progress", "component": "judgment_audit", "status": "scoring run 3 of 3"}
{"type": "component_complete", "component": "judgment_audit"}
{"type": "progress", "component": "autonomy", "status": "evaluating"}
{"type": "component_complete", "component": "autonomy"}
{"type": "progress", "component": "confidence", "status": "evaluating"}
{"type": "component_complete", "component": "confidence"}
{"type": "progress", "status": "generating summary"}
{"type": "complete", "session_id": "xxx"}
```

### GET /result/{session_id}
Returns stored AuditResult as JSON.

### GET /health
Returns `{"status": "ok"}`

### GET /
Serves index.html

## Frontend — Results Display

### Results appear in four tabbed sections (one per component)

**Tab navigation:** Trust Boundaries | Judgment Audit | Autonomy | Confidence

Each tab shows its component's results. The first tab (Trust Boundaries) is shown by default.

### Executive Summary Card (above tabs, always visible)

A card showing:
- Overall assessment in 2-3 sentences
- Three signal indicators:
  - Trust: ✅ All rules pass / ⚠️ X violations / ❌ Critical violation
  - Judgment: score/5 with color coding
  - Autonomy: Recommended level (L1-L4) with label
  - Confidence: Aligned / ⚠️ Mismatch / Under-Leveraged

### Trust Boundaries Tab

Table:
| Rule | Status | Explanation |
|------|--------|-------------|

Status color coding:
- PASS: green
- FAIL: red
- INSUFFICIENT DATA: amber

Below table: "Gaps flagged" section listing implicit rules the auditor recommends adding.

### Judgment Audit Tab

Same scorecard format as LLM-as-Judge:

| Dimension | Run 1 | Run 2 | Run 3 | Avg | Variance | Consistency |

Each row expandable to show reasoning per run.

Color coding same as LLM-as-Judge (green 4+, amber 3-3.9, red <3).

"What to fix first" recommendation section below.

### Autonomy Tab

Four factor cards in a vertical stack:

Each card shows:
- Factor name (Reversibility, Blast Radius, Precedent, Stakeholder Impact)
- Assessment: color-coded pill ("Supports autonomy" green / "Needs oversight" amber / "Requires approval" red)
- Reasoning text

Below cards:
- Recommended Level: Large text showing L1/L2/L3/L4 with full label
- Overall recommendation paragraph

### Confidence Tab

Three-section layout:

Section 1: Data Quality
- Rating with color (Strong green / Moderate amber / Weak red)
- Details paragraph

Section 2: Decision Certainty
- Rating with color (High / Medium / Low)
- Details paragraph

Section 3: Alignment Assessment
- Large indicator: ✅ Aligned / ⚠️ Mismatch Detected / 📊 Under-Leveraged
- Explanation paragraph
- Recommendation box with suggested next steps

## Theme & Styling

- Light theme: white background (#F7F8FA), white cards with subtle shadow, indigo accents (#4F46E5)
- Consistent with LLM-as-Judge and 360° VoC design language
- Base font: 16px
- Max width: 900px centered
- Mobile responsive — tabs stack vertically on mobile
- Privacy notice: "🔒 Your data is processed in real-time and not stored."
- Footer: "Decision Quality Auditor — Powered by GPT-4o-mini"

## Rate Limiting

- 5 audits per day per IP
- Localhost bypass for development
- Rate limit message: "Daily limit reached (5 audits per day). Resets at midnight."

## Error Handling

- Empty decision: "Please describe the decision to audit."
- Empty context (guided mode): "Please provide the data or context behind this decision."
- Empty rules (guided mode): "Please provide at least one rule or constraint."
- Decision too short: "The decision description is too short for a meaningful audit. Please add more detail."
- If a judgment run fails: retry once. Complete with available runs if retry fails.
- SSE connection drop: frontend polls GET /result/{session_id} every 3 seconds as fallback.

## File Structure

```
decision-auditor/
├── app/
│   ├── __init__.py
│   ├── main.py           # FastAPI app, endpoints, SSE, result store
│   ├── auditor.py         # Auditor agent, four evaluation components
│   └── models.py          # Pydantic models
├── index.html             # Frontend served by FastAPI at /
├── requirements.txt       # fastapi, uvicorn, openai, agents, pydantic
├── Procfile               # web: uvicorn app.main:app --host 0.0.0.0 --port $PORT
└── .gitignore             # .env, venv/, __pycache__/, *.pyc
```

## Deployment

1. GitHub: `gh repo create decision-auditor --public --push --source=.`
2. Railway: New Project → Deploy from GitHub → select decision-auditor
3. Variables (Raw Editor, uppercase): `OPENAI_API_KEY=sk-...`
4. Generate Domain

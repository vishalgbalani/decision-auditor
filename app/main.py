import asyncio
import json
import uuid
from datetime import date
from pathlib import Path
from typing import Dict, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

load_dotenv()

from app import auditor
from app.csv_analysis import CsvAnalysisError, analyze_csv
from app.models import AuditRequest, AuditResult

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent

app = FastAPI(title="Decision Quality Auditor")

# ---------------------------------------------------------------------------
# In-memory result store (not persisted — per privacy notice)
# ---------------------------------------------------------------------------

RESULTS: Dict[str, AuditResult] = {}

# ---------------------------------------------------------------------------
# Rate limiting: 5 audits/day/IP, localhost bypass
# ---------------------------------------------------------------------------

RATE_LIMIT_PER_DAY = 5
LOCALHOST_IPS = {"127.0.0.1", "::1", "testclient"}
_rate_state: Dict[str, Dict] = {}


def _client_ip(request: Request) -> str:
    if request.client:
        return request.client.host
    return "unknown"


def _is_rate_limited(ip: str) -> bool:
    if ip in LOCALHOST_IPS:
        return False
    today = date.today().isoformat()
    entry = _rate_state.get(ip)
    if entry is None or entry["date"] != today:
        _rate_state[ip] = {"date": today, "count": 0}
        entry = _rate_state[ip]
    return entry["count"] >= RATE_LIMIT_PER_DAY


def _record_audit(ip: str) -> None:
    if ip in LOCALHOST_IPS:
        return
    today = date.today().isoformat()
    entry = _rate_state.get(ip)
    if entry is None or entry["date"] != today:
        _rate_state[ip] = {"date": today, "count": 0}
        entry = _rate_state[ip]
    entry["count"] += 1


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def _validate(req: AuditRequest) -> Optional[str]:
    if not req.decision or not req.decision.strip():
        return "Please describe the decision to audit."

    if req.mode == "freeform":
        if len(req.decision.strip()) < 50:
            return "The decision description is too short for a meaningful audit. Please add more detail."
        return None

    # guided mode
    if len(req.decision.strip()) < 20:
        return "The decision description is too short for a meaningful audit. Please add more detail."
    if not req.context or not req.context.strip():
        return "Please provide the data or context behind this decision."
    if len(req.context.strip()) < 20:
        return "The decision description is too short for a meaningful audit. Please add more detail."
    if not req.rules or not req.rules.strip():
        return "Please provide at least one rule or constraint."
    if len(req.rules.strip()) < 10:
        return "Please provide at least one rule or constraint."
    return None


# ---------------------------------------------------------------------------
# SSE helpers
# ---------------------------------------------------------------------------

def _sse(payload: dict) -> str:
    return f"data: {json.dumps(payload)}\n\n"


async def _audit_stream(req: AuditRequest):
    try:
        session_id = str(uuid.uuid4())
        # Emitted first so the frontend can fall back to polling GET /result/{session_id}
        # if the SSE connection drops mid-stream.
        yield _sse({"type": "session", "session_id": session_id})

        decision, context, rules = req.decision, req.context, req.rules
        problem_statement = req.problem_statement.strip()

        if req.mode == "freeform":
            parsed = await auditor.parse_freeform(req.decision)
            decision = parsed.decision or req.decision
            context = parsed.context
            rules = parsed.rules

        if req.context_from_csv and req.context_from_csv.strip():
            context = (context + "\n\n" if context.strip() else "") + req.context_from_csv.strip()

        # Component 1: Trust Boundaries
        yield _sse({"type": "progress", "component": "trust_boundaries", "status": "evaluating"})
        trust = await auditor.run_trust_boundaries(decision, context, rules, problem_statement)
        yield _sse({"type": "component_complete", "component": "trust_boundaries"})

        # Component 2: Judgment Audit
        judgment_queue: asyncio.Queue = asyncio.Queue()

        async def on_progress(status: str):
            await judgment_queue.put(status)

        judgment_task = asyncio.create_task(
            auditor.run_judgment_audit(decision, context, rules, on_progress, problem_statement)
        )
        seen = 0
        while not judgment_task.done() or not judgment_queue.empty():
            try:
                status = await asyncio.wait_for(judgment_queue.get(), timeout=0.2)
                yield _sse({"type": "progress", "component": "judgment_audit", "status": status})
                seen += 1
            except asyncio.TimeoutError:
                continue
        judgment = await judgment_task
        yield _sse({"type": "component_complete", "component": "judgment_audit"})

        # Component 3: Autonomy
        yield _sse({"type": "progress", "component": "autonomy", "status": "evaluating"})
        autonomy = await auditor.run_autonomy(decision, context, rules, problem_statement)
        yield _sse({"type": "component_complete", "component": "autonomy"})

        # Component 4: Confidence
        yield _sse({"type": "progress", "component": "confidence", "status": "evaluating"})
        confidence = await auditor.run_confidence(decision, context, rules, problem_statement)
        yield _sse({"type": "component_complete", "component": "confidence"})

        # Verdict — reviews all four components together, resolves contradictions
        yield _sse({"type": "progress", "status": "generating verdict"})
        autonomy, verdict = await auditor.finalize_verdict(decision, trust, judgment, autonomy, confidence)

        result = AuditResult(
            session_id=session_id,
            decision_preview=decision[:100],
            trust_boundaries=trust,
            judgment_audit=judgment,
            autonomy=autonomy,
            confidence=confidence,
            verdict=verdict,
        )
        RESULTS[session_id] = result

        yield _sse({"type": "complete", "session_id": session_id})
    except Exception as exc:  # pragma: no cover - defensive
        yield _sse({"type": "error", "message": str(exc)})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.post("/audit")
async def audit(req: AuditRequest, request: Request):
    ip = _client_ip(request)

    if _is_rate_limited(ip):
        return JSONResponse(
            status_code=429,
            content={"error": "Daily limit reached (5 audits per day). Resets at midnight."},
        )

    error = _validate(req)
    if error:
        return JSONResponse(status_code=400, content={"error": error})

    _record_audit(ip)

    return StreamingResponse(
        _audit_stream(req),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/parse-context-csv")
async def parse_context_csv(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return JSONResponse(status_code=400, content={"error": "Please upload a .csv file."})

    raw = await file.read()
    if not raw:
        return JSONResponse(status_code=400, content={"error": "The CSV file is empty."})

    try:
        analysis = analyze_csv(raw)
    except CsvAnalysisError as exc:
        return JSONResponse(status_code=400, content={"error": str(exc)})

    return JSONResponse(content=analysis)


@app.get("/result/{session_id}")
async def get_result(session_id: str):
    result = RESULTS.get(session_id)
    if result is None:
        return JSONResponse(status_code=404, content={"error": "Session not found."})
    return JSONResponse(content=json.loads(result.model_dump_json()))


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def index():
    return FileResponse(ROOT_DIR / "index.html")

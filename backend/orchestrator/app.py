from __future__ import annotations

from fastapi import FastAPI, HTTPException

from backend.orchestrator.engine import AntigravityOrchestrator
from backend.orchestrator.models import (
    DetectionInput,
    DetectionOutput,
    NormalizedSignalBundle,
    PlanInput,
    PlanOutput,
    SignalInput,
    SimulationInput,
    SimulationOutput,
    TimelineOutput,
    make_ids,
    now_iso,
)
from backend.orchestrator.trace_export import build_antigravity_log_bundle

app = FastAPI(
    title="CIRO Orchestrator API",
    version="1.0.0",
    description="Crisis Intelligence & Response Orchestrator with Antigravity-centered workflow.",
)
engine = AntigravityOrchestrator()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/")
def project_overview() -> dict[str, object]:
    return {
        "project": "CIRO - Crisis Intelligence & Response Orchestrator",
        "status": "live",
        "challenge": "Google Antigravity Hackathon - Crisis Intelligence & Response Orchestrator",
        "docs": "/docs",
        "health": "/health",
        "demo_flow": [
            "POST /v1/signals/ingest",
            "POST /v1/incidents/detect",
            "POST /v1/actions/plan",
            "POST /v1/actions/simulate",
            "GET /v1/incidents/{incident_id}/timeline",
            "GET /v1/incidents/{incident_id}/antigravity/logs",
        ],
    }


@app.post("/v1/signals/ingest", response_model=NormalizedSignalBundle)
def ingest_signals(payload: SignalInput) -> NormalizedSignalBundle:
    incident_id, trace_id = make_ids(payload.incident_id)
    state = engine.ingest(
        incident_id=incident_id,
        area=payload.area,
        user_report=payload.user_report,
        social_posts=payload.social_posts,
        weather_signal=payload.weather_signal,
        traffic_signal=payload.traffic_signal,
        use_mock_data=payload.use_mock_data,
    )
    return NormalizedSignalBundle(
        incident_id=state.incident_id,
        trace_id=trace_id,
        timestamps={"ingested_at": now_iso()},
        area=state.area,
        normalized_texts=state.normalized_texts,
        sources={"weather": state.weather, "traffic": state.traffic},
        before_state={"incident_known": False},
        after_state={
            "incident_known": True,
            "signal_count": len(state.normalized_texts),
            "weather_source": state.weather.get("source"),
            "traffic_source": state.traffic.get("source"),
        },
    )


@app.post("/v1/incidents/detect", response_model=DetectionOutput)
def detect_incident(payload: DetectionInput) -> DetectionOutput:
    try:
        state = engine.detect(payload.incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="incident_id not found. Ingest first.") from exc

    detection = state.detection or {}
    _, trace_id = make_ids(state.incident_id)
    return DetectionOutput(
        incident_id=state.incident_id,
        trace_id=trace_id,
        timestamps={"detected_at": now_iso()},
        incident_type=detection.get("incident_type", "unknown"),
        severity=detection.get("severity", "low"),
        confidence=detection.get("confidence", 0.4),
        affected_area=detection.get("affected_area", state.area),
        evidence=detection.get("evidence", []),
        before_state={"detection_available": False},
        after_state={"detection_available": True},
    )


@app.post("/v1/actions/plan", response_model=PlanOutput)
def plan_actions(payload: PlanInput) -> PlanOutput:
    try:
        state = engine.plan_actions(payload.incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="incident_id not found. Ingest first.") from exc

    _, trace_id = make_ids(state.incident_id)
    return PlanOutput(
        incident_id=state.incident_id,
        trace_id=trace_id,
        timestamps={"planned_at": now_iso()},
        plan=state.plan,
        before_state={"plan_available": False},
        after_state={"plan_available": True, "planned_actions": len(state.plan)},
    )


@app.post("/v1/actions/simulate", response_model=SimulationOutput)
def simulate_actions(payload: SimulationInput) -> SimulationOutput:
    try:
        state = engine.simulate_actions(payload.incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="incident_id not found. Ingest first.") from exc

    _, trace_id = make_ids(state.incident_id)
    before_state = {
        "execution_status": "pending",
        "timeline_steps": len(state.timeline) - 1,
    }
    latest = state.timeline[-1]["details"]
    after_state = {
        "execution_status": "completed",
        "timeline_steps": len(state.timeline),
        "impact": latest.get("after", {}),
    }
    return SimulationOutput(
        incident_id=state.incident_id,
        trace_id=trace_id,
        timestamps={"simulated_at": now_iso()},
        execution_logs=state.execution_logs,
        before_state=before_state,
        after_state=after_state,
    )


@app.get("/v1/incidents/{incident_id}/timeline", response_model=TimelineOutput)
def get_timeline(incident_id: str) -> TimelineOutput:
    try:
        state = engine.get(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="incident_id not found.") from exc

    _, trace_id = make_ids(state.incident_id)
    return TimelineOutput(
        incident_id=state.incident_id,
        trace_id=trace_id,
        timestamps={"fetched_at": now_iso()},
        timeline=state.timeline,
        before_state={"timeline_steps": max(0, len(state.timeline) - 1)},
        after_state={"timeline_steps": len(state.timeline)},
    )


@app.get("/v1/incidents/{incident_id}/antigravity/logs")
def get_antigravity_logs(incident_id: str) -> dict:
    try:
        state = engine.get(incident_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="incident_id not found.") from exc

    _, trace_id = make_ids(state.incident_id)
    bundle = build_antigravity_log_bundle(state.incident_id, state.timeline)
    return {
        "status": "ok",
        "trace_id": trace_id,
        "timestamps": {"fetched_at": now_iso()},
        "before_state": {"bundle_available": False},
        "after_state": {"bundle_available": True, "timeline_steps": len(state.timeline)},
        "bundle": bundle,
    }

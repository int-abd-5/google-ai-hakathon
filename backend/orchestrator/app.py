from __future__ import annotations

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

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


@app.get("/", response_class=HTMLResponse)
def project_overview() -> str:
    return """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>CIRO Operator Console</title>
  <style>
    :root { color-scheme: light; font-family: Inter, Arial, sans-serif; }
    body { margin: 0; background: #f6f7f9; color: #172026; }
    header { background: #12343b; color: white; padding: 28px 24px; }
    main { max-width: 1080px; margin: 0 auto; padding: 24px; }
    h1 { margin: 0 0 8px; font-size: 30px; }
    h2 { margin: 0 0 12px; font-size: 18px; }
    p { line-height: 1.5; }
    .grid { display: grid; grid-template-columns: minmax(280px, 380px) 1fr; gap: 16px; }
    .panel { background: white; border: 1px solid #d9e0e4; border-radius: 8px; padding: 16px; }
    label { display: block; font-size: 13px; font-weight: 700; margin: 12px 0 6px; }
    input, textarea { width: 100%; box-sizing: border-box; border: 1px solid #c7d0d5; border-radius: 6px; padding: 10px; font: inherit; }
    textarea { min-height: 96px; resize: vertical; }
    button { width: 100%; margin-top: 14px; padding: 12px; border: 0; border-radius: 6px; background: #0f6b5f; color: white; font-weight: 800; cursor: pointer; }
    button:disabled { opacity: .65; cursor: wait; }
    pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #111b1f; color: #e9fbf8; padding: 12px; border-radius: 6px; min-height: 80px; }
    .cards { display: grid; gap: 12px; }
    .tag { display: inline-block; background: #e6f4f1; color: #0f6b5f; border-radius: 999px; padding: 4px 10px; font-size: 12px; font-weight: 800; }
    .links a { color: white; margin-right: 16px; }
    @media (max-width: 820px) { .grid { grid-template-columns: 1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>CIRO - Crisis Intelligence & Response Orchestrator</h1>
    <p>Multi-source crisis detection, coordinated response planning, action simulation, and Antigravity-style trace logs.</p>
    <div class="links"><a href="/docs">API Docs</a><a href="/health">Health</a></div>
  </header>
  <main>
    <div class="grid">
      <section class="panel">
        <span class="tag">Live Demo</span>
        <h2>Incident Intake</h2>
        <label for="area">Affected area</label>
        <input id="area" value="G-10" />
        <label for="report">Primary report</label>
        <textarea id="report">Flash flood in G-10, vehicles are stranded for 30 minutes.</textarea>
        <label for="posts">Social posts, one per line</label>
        <textarea id="posts">Heavy rainfall alert in G-10
Traffic congestion is spiking near the main boulevard</textarea>
        <button id="run" onclick="runCiro()">Run CIRO Orchestration</button>
      </section>
      <section class="cards">
        <div class="panel"><h2>Detected Situation</h2><pre id="detection">Waiting for run...</pre></div>
        <div class="panel"><h2>Recommended Actions</h2><pre id="plan">Waiting for run...</pre></div>
        <div class="panel"><h2>Simulation Outcome</h2><pre id="simulation">Waiting for run...</pre></div>
        <div class="panel"><h2>Antigravity Trace</h2><pre id="trace">Waiting for run...</pre></div>
      </section>
    </div>
  </main>
  <script>
    async function postJson(path, payload) {
      const res = await fetch(path, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!res.ok) throw new Error(await res.text());
      return res.json();
    }
    async function runCiro() {
      const button = document.getElementById("run");
      button.disabled = true;
      button.textContent = "Running...";
      try {
        const area = document.getElementById("area").value;
        const user_report = document.getElementById("report").value;
        const social_posts = document.getElementById("posts").value.split("\\n").map(x => x.trim()).filter(Boolean);
        const ingest = await postJson("/v1/signals/ingest", { area, user_report, social_posts, use_mock_data: true });
        const incident_id = ingest.incident_id;
        const detection = await postJson("/v1/incidents/detect", { incident_id });
        const plan = await postJson("/v1/actions/plan", { incident_id });
        const simulation = await postJson("/v1/actions/simulate", { incident_id });
        const trace = await fetch(`/v1/incidents/${incident_id}/antigravity/logs`).then(r => r.json());
        document.getElementById("detection").textContent = JSON.stringify(detection, null, 2);
        document.getElementById("plan").textContent = JSON.stringify(plan.plan, null, 2);
        document.getElementById("simulation").textContent = JSON.stringify(simulation.after_state, null, 2);
        document.getElementById("trace").textContent = JSON.stringify(trace.bundle.workplan, null, 2);
      } catch (err) {
        document.getElementById("trace").textContent = String(err);
      } finally {
        button.disabled = false;
        button.textContent = "Run CIRO Orchestration";
      }
    }
  </script>
</body>
</html>
"""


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

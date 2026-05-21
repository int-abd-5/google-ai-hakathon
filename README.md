# CIRO Monorepo (Crisis Intelligence & Response Orchestrator)

Integrated hackathon submission for **Challenge 3: CIRO** using:
- Android mobile operator app (`mobile/android`)
- Python orchestration backend (`backend/orchestrator`)
- Reused CrisisNLP modules (`backend/nlp/crisisnlp_legacy`)
- Action simulators (`backend/simulators`)

## What This Prototype Demonstrates

End-to-end CIRO flow:
1. Multi-source signal ingestion (`user report + social posts + weather + traffic`)
2. Situation detection (`incident type + severity + confidence + evidence`)
3. Coordinated action planning (Antigravity-centered orchestrator workflow)
4. Action simulation (`traffic reroute + emergency dispatch + public alerts`)
5. Outcome visualization (`before/after state + execution logs + timeline`)

## Repository Layout

- `mobile/android`: Kotlin Android app upgraded for CIRO operator workflow.
- `backend/orchestrator`: FastAPI APIs and orchestration engine.
- `backend/nlp`: CrisisNLP bridge and migrated legacy NLP assets.
- `backend/simulators`: Mock/real adapters and simulation execution.
- `docs/demo`: Architecture, runbook, and demo storyboard.
- `tests`: Unit/integration/reliability tests.

## API Endpoints

- `POST /v1/signals/ingest`
- `POST /v1/incidents/detect`
- `POST /v1/actions/plan`
- `POST /v1/actions/simulate`
- `GET /v1/incidents/{id}/timeline`

Shared response envelope fields across APIs:
- `status`
- `trace_id`
- `timestamps`
- `before_state`
- `after_state`

## Antigravity Usage (Core Orchestration)

Antigravity is represented as the **central orchestration layer** in `AntigravityOrchestrator`:
- signal intake coordination
- detection coordination
- planning across named agents (`detection_agent`, `routing_agent`, `dispatch_agent`, `notification_agent`)
- action execution orchestration
- full trace timeline emission

For offline demo reliability, this build uses deterministic local orchestration with trace semantics compatible with an Antigravity execution model.

## Quick Start

### 1) Backend

```bash
python -m pip install -r backend/requirements.txt
python -m backend.orchestrator
```

Backend runs at: `http://localhost:8000`

### 2) Tests

```bash
pytest -q
```

### 3) Mobile App

1. Open `mobile/android` in Android Studio.
2. Run on emulator/device.
3. Ensure backend is running locally and emulator can access `http://10.0.2.2:8000`.
4. Use the intake form, then tap **Run CIRO Orchestration**.

## Tool/API Matrix

- NLP classification/detection: `backend/nlp/pipeline.py` (+ reusable legacy assets)
- Weather/traffic sources: hybrid mode with provided signal or mock fallback
- Simulation tools:
  - route update simulation
  - dispatch ticket simulation
  - notification simulation

## Assumptions

- Antigravity credentials/runtime will be available for final hosted or judged integration.
- If real APIs are unavailable, mock fallback mode is used by default.
- Existing CrisisNLP assets are reused before retraining new models.
- Priority is challenge compliance and demo reliability over production hardening.

## Known Limitations

- External real-weather/real-traffic calls are represented with fallback stubs in this version.
- In-memory incident state is not persisted (single-process demo mode).
- Legacy deep models are integrated as reusable assets but not required for the deterministic demo path.


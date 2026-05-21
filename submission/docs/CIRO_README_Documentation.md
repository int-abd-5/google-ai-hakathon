# CIRO README / Documentation

## 1) Solution Overview
CIRO is a mobile-first crisis orchestration system designed for urban emergency response scenarios such as flooding, heatwaves, road blockages, and accidents.  
It implements the full challenge flow:

1. Multi-source ingest  
2. Situation detection  
3. Coordinated action planning  
4. Action simulation  
5. Outcome visualization with logs/traces

## 2) Architecture
- `mobile/android`: Operator mobile app (incident intake, detection card, action view, simulation results, trace timeline)
- `backend/orchestrator`: FastAPI service + orchestration engine
- `backend/nlp`: CrisisNLP bridge plus reused NLP modules
- `backend/simulators`: weather/traffic source adapters and action simulators
- `docs/demo`: runbook, storyboard, architecture map, trace export script

## 3) Agentic Workflow
### Agents
- `signal_intake_agent`: normalizes incoming signals
- `detection_agent`: infers incident type, severity, confidence
- `antigravity_planner_agent`: builds prioritized coordinated actions
- `execution_agent`: simulates response execution and produces impact logs

### Workflow
1. Ingest: text + social + weather + traffic
2. Detect: event type + severity + confidence + evidence
3. Plan: reroute, dispatch, and alert actions with rationale
4. Simulate: create route update, emergency ticket, alert delivery
5. Trace: timeline and Antigravity-style log bundle

## 4) APIs / Integrations
### Public API Endpoints
- `POST /v1/signals/ingest`
- `POST /v1/incidents/detect`
- `POST /v1/actions/plan`
- `POST /v1/actions/simulate`
- `GET /v1/incidents/{id}/timeline`
- `GET /v1/incidents/{id}/antigravity/logs`

### Mock / Real Strategy
Hybrid approach:
- Use provided/real signals when available
- Automatic fallback to deterministic mocks for demo reliability

## 5) Antigravity Usage
Antigravity-centered orchestration is represented via:
- structured multi-agent stages
- planning and execution trace timeline
- task/workplan/decision/action-export bundle (`/antigravity/logs`)

## 6) Innovation Highlights
- Coordinated response rather than simple summarization
- Confidence-aware detection
- Before/after impact state output
- End-to-end traceability for judging transparency

## 7) Reliability and Testing
Executed tests:
- unit tests for detection heuristics
- integration tests for full ingest->simulate flow
- reliability tests for fallback and noisy input

Local run command:
```bash
pytest tests -q -s
```

## 8) Assumptions and Limitations
- Current build uses in-memory incident state
- External API adapters are fallback-safe and can be replaced with live keys
- Demo reliability prioritized over production hardening

## 9) Run Instructions
### Backend
```bash
python -m pip install -r backend/requirements.txt
python -m backend.orchestrator
```

### Mobile App
1. Open `mobile/android` in Android Studio  
2. Keep backend running on `localhost:8000`  
3. Android emulator uses `http://10.0.2.2:8000`


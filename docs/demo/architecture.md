# CIRO Architecture Map

```mermaid
flowchart LR
    M["Mobile App (Android Operator UI)"] --> I["/v1/signals/ingest"]
    I --> O["AntigravityOrchestrator"]
    O --> N["NLP Bridge (CrisisNLP Reuse)"]
    O --> W["Weather Adapter (real/mock)"]
    O --> T["Traffic Adapter (real/mock)"]
    O --> D["/v1/incidents/detect"]
    D --> P["/v1/actions/plan"]
    P --> S["/v1/actions/simulate"]
    S --> X["Simulators: reroute/dispatch/alerts"]
    X --> TL["/v1/incidents/{id}/timeline"]
    TL --> M
```

## Agent Roles

- `signal_intake_agent`: ingest and normalize multi-source inputs
- `detection_agent`: infer incident type/severity/confidence
- `antigravity_planner_agent`: produce coordinated prioritized actions
- `execution_agent`: run action simulation and publish impact logs


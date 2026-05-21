# CIRO Demo Runbook

## Backend Startup

```bash
python -m pip install -r backend/requirements.txt
python -m backend.orchestrator
```

Health check:

```bash
curl http://localhost:8000/health
```

## API Quick Verification

```bash
curl -X POST http://localhost:8000/v1/signals/ingest ^
  -H "Content-Type: application/json" ^
  -d "{\"area\":\"G-10\",\"user_report\":\"Flash flood in G-10, vehicles stuck\",\"social_posts\":[\"Heavy rain warning\",\"Traffic spike\"],\"use_mock_data\":true}"
```

Then chain:
- `POST /v1/incidents/detect`
- `POST /v1/actions/plan`
- `POST /v1/actions/simulate`
- `GET /v1/incidents/{id}/timeline`
- `GET /v1/incidents/{id}/antigravity/logs`

## Export Antigravity Log Files

With backend running:

```bash
python docs/demo/export_antigravity_logs.py
```

Generated files are written to:
- `docs/demo/antigravity_logs/antigravity_bundle_<incident>_<timestamp>.json`
- `docs/demo/antigravity_logs/antigravity_timeline_<incident>_<timestamp>.jsonl`
- `docs/demo/antigravity_logs/LATEST.md`

## Mobile Demo

1. Launch Android app.
2. Fill incident input (or use defaults).
3. Tap **Run CIRO Orchestration**.
4. Show:
   - incident card
   - recommended actions
   - simulation logs
   - timeline trace

## Failure Handling for Live Demo

- If external APIs fail, keep `use_mock_data=true`.
- If backend is not reachable from emulator:
  - confirm backend is running on port `8000`
  - use `10.0.2.2` in Android emulator.
- If one stage fails, rerun from intake and capture error message card.

# CIRO Backend

FastAPI backend for CIRO orchestration.

## Start

```bash
python -m pip install -r backend/requirements.txt
python -m backend.orchestrator
```

## Endpoints

- `POST /v1/signals/ingest`
- `POST /v1/incidents/detect`
- `POST /v1/actions/plan`
- `POST /v1/actions/simulate`
- `GET /v1/incidents/{id}/timeline`

## Tests

```bash
pytest tests -q -s
```


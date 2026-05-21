# CIRO Mobile Operator App (Android)

This Android app is the submission-facing mobile client for CIRO.

## Screens/Flow

1. Incident intake (area, report text, social posts)
2. Trigger orchestration
3. Live incident card (type, severity, confidence)
4. Recommended actions
5. Simulation results
6. Antigravity trace timeline

## Backend Target

- Emulator base URL: `http://10.0.2.2:8000`
- Required API routes:
  - `POST /v1/signals/ingest`
  - `POST /v1/incidents/detect`
  - `POST /v1/actions/plan`
  - `POST /v1/actions/simulate`
  - `GET /v1/incidents/{id}/timeline`

## Run

1. Start backend from repo root:
   ```bash
   python -m backend.orchestrator
   ```
2. Open `mobile/android` in Android Studio.
3. Run on emulator/device.


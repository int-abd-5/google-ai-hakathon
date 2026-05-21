from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import requests


BASE_URL = "http://127.0.0.1:8000"
OUT_DIR = Path(__file__).resolve().parent / "antigravity_logs"


def run() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ingest_payload = {
        "area": "G-10",
        "user_report": "Flash flood in G-10 and vehicles stranded for 30 minutes.",
        "social_posts": [
            "Heavy rainfall alert in G-10",
            "Traffic congestion is spiking near the main boulevard",
        ],
        "use_mock_data": True,
    }

    ingest = requests.post(f"{BASE_URL}/v1/signals/ingest", json=ingest_payload, timeout=20)
    ingest.raise_for_status()
    incident_id = ingest.json()["incident_id"]

    for route in ("detect", "plan", "simulate"):
        resp = requests.post(
            f"{BASE_URL}/v1/{'incidents' if route == 'detect' else 'actions'}/{route}",
            json={"incident_id": incident_id},
            timeout=20,
        )
        resp.raise_for_status()

    logs_resp = requests.get(f"{BASE_URL}/v1/incidents/{incident_id}/antigravity/logs", timeout=20)
    logs_resp.raise_for_status()
    payload = logs_resp.json()

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    json_path = OUT_DIR / f"antigravity_bundle_{incident_id}_{stamp}.json"
    jsonl_path = OUT_DIR / f"antigravity_timeline_{incident_id}_{stamp}.jsonl"

    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    timeline = payload["bundle"]["raw_timeline"]
    with jsonl_path.open("w", encoding="utf-8") as f:
        for event in timeline:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    summary_path = OUT_DIR / "LATEST.md"
    summary_path.write_text(
        (
            f"# Antigravity Trace Export\n\n"
            f"- Incident ID: `{incident_id}`\n"
            f"- Bundle: `{json_path.name}`\n"
            f"- Timeline JSONL: `{jsonl_path.name}`\n"
            f"- Exported (UTC): `{stamp}`\n"
        ),
        encoding="utf-8",
    )
    print(f"Exported:\n- {json_path}\n- {jsonl_path}\n- {summary_path}")


if __name__ == "__main__":
    run()


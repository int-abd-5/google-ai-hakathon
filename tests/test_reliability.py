from __future__ import annotations

from fastapi.testclient import TestClient

from backend.orchestrator.app import app


def test_hybrid_fallback_uses_provided_sources_when_available() -> None:
    client = TestClient(app)
    resp = client.post(
        "/v1/signals/ingest",
        json={
            "area": "George Town",
            "user_report": "Pani bhar gaya hai aur traffic ruk gaya hai.",
            "social_posts": ["G-10 mein flash flooding", "gaariyan phans gayi hain"],
            "use_mock_data": False,
            "weather_signal": {"rainfall_mm_per_hr": 41, "alert_level": "red"},
            "traffic_signal": {"congestion_index": 0.92, "blocked_roads": 3},
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["sources"]["weather"]["source"] == "provided"
    assert data["sources"]["traffic"]["source"] == "provided"


def test_noisy_conflicting_input_still_generates_plan() -> None:
    client = TestClient(app)
    ingest = client.post(
        "/v1/signals/ingest",
        json={
            "area": "Lahore",
            "user_report": "maybe maybe not, random rumor, but roads blocked and rain alert",
            "social_posts": ["unclear info", "traffic jam near bridge", "heavy rain incoming"],
            "use_mock_data": True,
        },
    )
    incident_id = ingest.json()["incident_id"]
    detect = client.post("/v1/incidents/detect", json={"incident_id": incident_id})
    assert detect.status_code == 200
    plan = client.post("/v1/actions/plan", json={"incident_id": incident_id})
    assert plan.status_code == 200
    assert len(plan.json()["plan"]) == 3


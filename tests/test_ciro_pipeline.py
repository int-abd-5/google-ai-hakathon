from __future__ import annotations

from fastapi.testclient import TestClient

from backend.orchestrator.app import app


def test_full_flow_ingest_detect_plan_simulate_timeline() -> None:
    client = TestClient(app)
    ingest = client.post(
        "/v1/signals/ingest",
        json={
            "area": "G-10",
            "user_report": "Flash flood in G-10 and cars are stuck.",
            "social_posts": ["Heavy rain since 30 mins", "Road blockage near signal"],
            "use_mock_data": True,
        },
    )
    assert ingest.status_code == 200
    ingest_data = ingest.json()
    assert ingest_data["status"] == "ok"
    assert ingest_data["incident_id"].startswith("inc-")

    incident_id = ingest_data["incident_id"]

    detect = client.post("/v1/incidents/detect", json={"incident_id": incident_id})
    assert detect.status_code == 200
    detect_data = detect.json()
    assert detect_data["incident_type"] in {"urban_flooding", "road_blockage", "unknown"}
    assert 0 <= detect_data["confidence"] <= 1

    plan = client.post("/v1/actions/plan", json={"incident_id": incident_id})
    assert plan.status_code == 200
    plan_data = plan.json()
    assert len(plan_data["plan"]) == 3
    assert plan_data["plan"][0]["action"] == "traffic_reroute"

    simulate = client.post("/v1/actions/simulate", json={"incident_id": incident_id})
    assert simulate.status_code == 200
    sim_data = simulate.json()
    assert len(sim_data["execution_logs"]) == 3
    assert sim_data["after_state"]["execution_status"] == "completed"

    timeline = client.get(f"/v1/incidents/{incident_id}/timeline")
    assert timeline.status_code == 200
    timeline_data = timeline.json()
    assert len(timeline_data["timeline"]) >= 4
    assert timeline_data["timeline"][-1]["step"] == "actions_simulated"


def test_missing_incident_returns_404() -> None:
    client = TestClient(app)
    detect = client.post("/v1/incidents/detect", json={"incident_id": "inc-missing"})
    assert detect.status_code == 404


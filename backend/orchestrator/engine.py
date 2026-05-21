from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from backend.nlp.pipeline import CrisisNLPBridge
from backend.orchestrator.models import ActionPlanItem, now_iso
from backend.simulators.adapters import ResponseSimulator, TrafficAdapter, WeatherAdapter


@dataclass
class IncidentState:
    incident_id: str
    area: str
    normalized_texts: list[str] = field(default_factory=list)
    weather: dict[str, Any] = field(default_factory=dict)
    traffic: dict[str, Any] = field(default_factory=dict)
    detection: dict[str, Any] | None = None
    plan: list[dict[str, Any]] = field(default_factory=list)
    execution_logs: list[dict[str, Any]] = field(default_factory=list)
    timeline: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=now_iso)
    updated_at: str = field(default_factory=now_iso)


class AntigravityOrchestrator:
    """
    Central workflow engine for CIRO.
    Antigravity is modeled as the primary planner/executor interface here.
    """

    def __init__(self) -> None:
        self._memory: dict[str, IncidentState] = {}
        self._weather = WeatherAdapter()
        self._traffic = TrafficAdapter()
        self._sim = ResponseSimulator()
        self._nlp = CrisisNLPBridge()

    @staticmethod
    def _weather_score(weather: dict[str, Any]) -> float:
        rainfall = float(weather.get("rainfall_mm_per_hr", 0))
        level = str(weather.get("alert_level", "")).lower()
        if rainfall >= 30 or level == "red":
            return 2.0
        if rainfall >= 18 or level == "orange":
            return 1.2
        if rainfall >= 8 or level == "yellow":
            return 0.7
        return 0.2

    @staticmethod
    def _traffic_score(traffic: dict[str, Any]) -> float:
        congestion = float(traffic.get("congestion_index", 0))
        blocked = int(traffic.get("blocked_roads", 0))
        if congestion >= 0.8 or blocked >= 2:
            return 1.8
        if congestion >= 0.6:
            return 1.0
        if congestion >= 0.4:
            return 0.6
        return 0.3

    def ingest(
        self,
        incident_id: str,
        area: str,
        user_report: str,
        social_posts: list[str],
        weather_signal: dict[str, Any] | None,
        traffic_signal: dict[str, Any] | None,
        use_mock_data: bool,
    ) -> IncidentState:
        weather = self._weather.get_signal(area, use_mock_data, weather_signal)
        traffic = self._traffic.get_signal(area, use_mock_data, traffic_signal)

        state = IncidentState(
            incident_id=incident_id,
            area=area,
            normalized_texts=[user_report.strip(), *(s.strip() for s in social_posts if s.strip())],
            weather=weather,
            traffic=traffic,
        )
        state.timeline.append(
            {
                "step": "signals_ingested",
                "agent": "signal_intake_agent",
                "details": {
                    "source_count": len(state.normalized_texts) + 2,
                    "weather_source": weather.get("source"),
                    "traffic_source": traffic.get("source"),
                },
                "timestamp": now_iso(),
            }
        )
        state.updated_at = now_iso()
        self._memory[incident_id] = state
        return state

    def detect(self, incident_id: str) -> IncidentState:
        state = self._memory[incident_id]
        detection = self._nlp.detect(
            texts=state.normalized_texts,
            area_hint=state.area,
            weather_severity=self._weather_score(state.weather),
            traffic_severity=self._traffic_score(state.traffic),
        )
        state.detection = {
            "incident_type": detection.incident_type,
            "severity": detection.severity,
            "confidence": detection.confidence,
            "affected_area": detection.affected_area,
            "evidence": detection.evidence,
        }
        state.timeline.append(
            {
                "step": "incident_detected",
                "agent": "detection_agent",
                "details": state.detection,
                "timestamp": now_iso(),
            }
        )
        state.updated_at = now_iso()
        return state

    def plan_actions(self, incident_id: str) -> IncidentState:
        state = self._memory[incident_id]
        detection = state.detection or {
            "incident_type": "unknown",
            "severity": "low",
            "confidence": 0.4,
            "affected_area": state.area,
            "evidence": [],
        }

        actions = [
            ActionPlanItem(
                priority=1,
                action="traffic_reroute",
                rationale=f"Reduce congestion risk in {state.area} for {detection['incident_type']}.",
                owner="routing_agent",
            ),
            ActionPlanItem(
                priority=2,
                action="emergency_dispatch",
                rationale=f"Dispatch based on severity={detection['severity']} with confidence={detection['confidence']}.",
                owner="dispatch_agent",
            ),
            ActionPlanItem(
                priority=3,
                action="public_alert",
                rationale="Notify residents and commuters with safe-route guidance.",
                owner="notification_agent",
            ),
        ]
        state.plan = [a.model_dump() for a in actions]
        state.timeline.append(
            {
                "step": "actions_planned",
                "agent": "antigravity_planner_agent",
                "details": {"plan": state.plan},
                "timestamp": now_iso(),
            }
        )
        state.updated_at = now_iso()
        return state

    def simulate_actions(self, incident_id: str) -> IncidentState:
        state = self._memory[incident_id]
        detection = state.detection or {}
        severity = detection.get("severity", "low")
        incident_type = detection.get("incident_type", "unknown")

        logs = [
            self._sim.reroute_traffic(state.area, incident_id),
            self._sim.dispatch_emergency(state.area, incident_id, severity),
            self._sim.send_public_alert(state.area, incident_type, severity),
        ]
        before = {
            "traffic_congestion_index": state.traffic.get("congestion_index", 0.5),
            "dispatch_status": "pending",
            "public_alert_status": "not_sent",
        }
        avg_reduction = sum(int(log.get("reduced_congestion_pct", 0)) for log in logs) / len(logs)
        after = {
            "traffic_congestion_index": round(max(0.1, before["traffic_congestion_index"] - (avg_reduction / 100)), 2),
            "dispatch_status": "assigned",
            "public_alert_status": "sent",
            "tickets_created": [l.get("ticket_id") for l in logs if l.get("ticket_id")],
        }
        state.execution_logs = logs
        state.timeline.append(
            {
                "step": "actions_simulated",
                "agent": "execution_agent",
                "details": {"execution_logs": logs, "before": before, "after": after},
                "timestamp": now_iso(),
            }
        )
        state.updated_at = now_iso()
        return state

    def get(self, incident_id: str) -> IncidentState:
        return self._memory[incident_id]


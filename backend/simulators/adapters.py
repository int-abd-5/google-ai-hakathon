from __future__ import annotations

from datetime import UTC, datetime
from random import randint


class WeatherAdapter:
    def get_signal(self, area: str, mock: bool, provided_signal: dict | None = None) -> dict:
        if provided_signal:
            return {"source": "provided", **provided_signal}

        if mock:
            return {
                "source": "mock_weather",
                "area": area,
                "rainfall_mm_per_hr": 34,
                "temperature_c": 31,
                "alert_level": "orange",
            }

        return {
            "source": "real_weather_unavailable_fallback",
            "area": area,
            "rainfall_mm_per_hr": 22,
            "temperature_c": 33,
            "alert_level": "yellow",
        }


class TrafficAdapter:
    def get_signal(self, area: str, mock: bool, provided_signal: dict | None = None) -> dict:
        if provided_signal:
            return {"source": "provided", **provided_signal}

        if mock:
            return {
                "source": "mock_traffic",
                "area": area,
                "congestion_index": 0.86,
                "blocked_roads": 2,
            }

        return {
            "source": "real_traffic_unavailable_fallback",
            "area": area,
            "congestion_index": 0.61,
            "blocked_roads": 1,
        }


class ResponseSimulator:
    def reroute_traffic(self, area: str, incident_id: str) -> dict:
        return {
            "action": "traffic_reroute",
            "status": "completed",
            "area": area,
            "route_update_id": f"route-{incident_id[-6:]}",
            "reduced_congestion_pct": randint(12, 27),
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def dispatch_emergency(self, area: str, incident_id: str, severity: str) -> dict:
        units = 1 if severity in {"low", "medium"} else 2
        if severity == "critical":
            units = 3
        return {
            "action": "emergency_dispatch",
            "status": "completed",
            "area": area,
            "ticket_id": f"emg-{incident_id[-8:]}",
            "units_dispatched": units,
            "eta_minutes": max(4, 14 - (2 * units)),
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def send_public_alert(self, area: str, incident_type: str, severity: str) -> dict:
        return {
            "action": "public_alert",
            "status": "completed",
            "channel": "mobile_push",
            "audience_area": area,
            "template": f"{incident_type}_{severity}",
            "estimated_reach": 5000 if severity in {"high", "critical"} else 1800,
            "timestamp": datetime.now(UTC).isoformat(),
        }


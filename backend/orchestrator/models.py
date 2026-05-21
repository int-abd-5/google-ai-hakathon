from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class SignalInput(BaseModel):
    incident_id: str | None = None
    area: str = Field(default="G-10")
    user_report: str
    social_posts: list[str] = Field(default_factory=list)
    weather_signal: dict[str, Any] | None = None
    traffic_signal: dict[str, Any] | None = None
    coordinates: dict[str, float] | None = None
    use_mock_data: bool = True


class NormalizedSignalBundle(BaseModel):
    incident_id: str
    status: Literal["ok"] = "ok"
    trace_id: str
    timestamps: dict[str, str]
    area: str
    normalized_texts: list[str]
    sources: dict[str, Any]
    before_state: dict[str, Any]
    after_state: dict[str, Any]


class DetectionInput(BaseModel):
    incident_id: str


class DetectionOutput(BaseModel):
    incident_id: str
    status: Literal["ok"] = "ok"
    trace_id: str
    timestamps: dict[str, str]
    incident_type: str
    severity: str
    confidence: float
    affected_area: str
    evidence: list[str]
    before_state: dict[str, Any]
    after_state: dict[str, Any]


class PlanInput(BaseModel):
    incident_id: str


class ActionPlanItem(BaseModel):
    priority: int
    action: str
    rationale: str
    owner: str


class PlanOutput(BaseModel):
    incident_id: str
    status: Literal["ok"] = "ok"
    trace_id: str
    timestamps: dict[str, str]
    plan: list[ActionPlanItem]
    before_state: dict[str, Any]
    after_state: dict[str, Any]


class SimulationInput(BaseModel):
    incident_id: str


class SimulationOutput(BaseModel):
    incident_id: str
    status: Literal["ok"] = "ok"
    trace_id: str
    timestamps: dict[str, str]
    execution_logs: list[dict[str, Any]]
    before_state: dict[str, Any]
    after_state: dict[str, Any]


class TimelineOutput(BaseModel):
    incident_id: str
    status: Literal["ok"] = "ok"
    trace_id: str
    timestamps: dict[str, str]
    timeline: list[dict[str, Any]]
    before_state: dict[str, Any]
    after_state: dict[str, Any]


def now_iso() -> str:
    return datetime.now(UTC).isoformat()


def make_ids(existing_incident_id: str | None = None) -> tuple[str, str]:
    incident_id = existing_incident_id or f"inc-{uuid4().hex[:10]}"
    trace_id = f"trace-{uuid4().hex[:10]}"
    return incident_id, trace_id


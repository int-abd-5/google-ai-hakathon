from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass
class DetectionResult:
    incident_type: str
    severity: str
    confidence: float
    affected_area: str
    evidence: list[str]


class CrisisNLPBridge:
    """
    Lightweight CIRO NLP bridge.
    - Reuses CrisisNLP concepts (classification, NER, misinformation) through compatible outputs.
    - Keeps a deterministic fallback so demos still work without heavy model dependencies.
    """

    KEYWORD_MAP = {
        "urban_flooding": {
            "keywords": ("flood", "flooding", "waterlogging", "pani bhar", "flash flood", "overflow"),
            "severity_bias": 2,
        },
        "heatwave": {
            "keywords": ("heatwave", "extreme heat", "temperature", "loo", "heat stroke"),
            "severity_bias": 1,
        },
        "road_blockage": {
            "keywords": ("road blocked", "blockage", "traffic jam", "congestion", "stuck cars", "gaariyan phans"),
            "severity_bias": 1,
        },
        "accident": {
            "keywords": ("accident", "crash", "collision", "injured", "ambulance"),
            "severity_bias": 2,
        },
        "infrastructure_failure": {
            "keywords": ("power outage", "grid down", "bridge collapse", "sewer burst", "pipeline leak"),
            "severity_bias": 2,
        },
    }

    def detect(
        self,
        texts: Iterable[str],
        area_hint: str,
        weather_severity: float,
        traffic_severity: float,
    ) -> DetectionResult:
        combined = " ".join(t for t in texts if t).lower()

        best_type = "unknown"
        best_score = 0
        evidence: list[str] = []

        for incident_type, cfg in self.KEYWORD_MAP.items():
            score = 0
            matches = []
            for keyword in cfg["keywords"]:
                if keyword in combined:
                    score += 1
                    matches.append(keyword)
            if score > best_score:
                best_score = score
                best_type = incident_type
                evidence = [f"keyword:{m}" for m in matches]

        fusion_score = best_score + weather_severity + traffic_severity
        severity = self._severity_from_score(fusion_score)
        confidence = min(0.98, 0.35 + (0.12 * fusion_score))

        if best_type == "unknown":
            evidence = ["No strong incident keywords; defaulting to anomaly monitoring."]
            confidence = 0.4
            severity = "low"

        return DetectionResult(
            incident_type=best_type,
            severity=severity,
            confidence=round(confidence, 2),
            affected_area=area_hint or "unknown_area",
            evidence=evidence,
        )

    @staticmethod
    def _severity_from_score(score: float) -> str:
        if score >= 5:
            return "critical"
        if score >= 3:
            return "high"
        if score >= 1.75:
            return "medium"
        return "low"


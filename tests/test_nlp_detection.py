from __future__ import annotations

from backend.nlp.pipeline import CrisisNLPBridge


def test_keyword_detection_prefers_flooding() -> None:
    nlp = CrisisNLPBridge()
    result = nlp.detect(
        texts=[
            "Flash flood in G-10",
            "waterlogging and vehicles stuck",
        ],
        area_hint="G-10",
        weather_severity=1.3,
        traffic_severity=1.2,
    )
    assert result.incident_type == "urban_flooding"
    assert result.severity in {"high", "critical"}
    assert result.confidence >= 0.6


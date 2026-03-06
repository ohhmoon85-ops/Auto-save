"""
A-SARP Core: Multi-Source Data Fusion & Anomaly Detection Engine
파일: asarp/detect/fusion_pipeline.py
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional

import numpy as np
from scipy import stats

logger = logging.getLogger("asarp.detect")


# ─────────────────────────────────────────
# 도메인 모델
# ─────────────────────────────────────────

class AnomalyType(str, Enum):
    THERMAL_ANOMALY   = "THERMAL_ANOMALY"
    POWER_LEAKAGE     = "POWER_LEAKAGE"
    MICRO_VIBRATION   = "MICRO_VIBRATION"
    ACOUSTIC_CRY      = "ACOUSTIC_CRY"
    CO2_SPIKE         = "CO2_SPIKE"
    STRUCTURAL_CREAK  = "STRUCTURAL_CREAK"
    OSINT_DISTRESS    = "OSINT_DISTRESS"

class PriorityClass(str, Enum):
    CRITICAL     = "CRITICAL"
    HIGH         = "HIGH"
    MEDIUM       = "MEDIUM"
    LOW          = "LOW"
    UNCLASSIFIED = "UNCLASSIFIED"

@dataclass
class AnomalyFlag:
    flag_type: AnomalyType
    severity: str
    raw_value: float
    threshold_exceeded_by: float
    detected_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

@dataclass
class GeoLocation:
    lat: float
    lon: float
    alt_m: float = 0.0
    accuracy_m: float = 50.0

@dataclass
class SensorReading:
    """SIGINT/IoT 센서 단일 판독값"""
    sensor_id: str
    vibration_hz: float
    power_watts: float
    co2_ppm: float
    thermal_celsius: float
    timestamp_utc: datetime

@dataclass
class OSINTRecord:
    """소셜/현지 텍스트 데이터"""
    source: str
    raw_text: str
    language: str = "ko"

@dataclass
class GEOINTFrame:
    """위성 이미지 메타데이터"""
    satellite_id: str
    thermal_signature_celsius: float
    resolution_m: float
    lidar_ref: Optional[str] = None

@dataclass
class SubjectEntity:
    """구조 대상자 통합 객체"""
    entity_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    geolocation: Optional[GeoLocation] = None
    confidence_score: float = 0.0
    priority_class: PriorityClass = PriorityClass.UNCLASSIFIED
    anomaly_flags: list[AnomalyFlag] = field(default_factory=list)
    raw_sources: dict[str, Any] = field(default_factory=dict)
    audit_trail: list[dict] = field(default_factory=list)
    void_probability: float = 0.0
    estimated_survival_hours: float = 72.0

    def add_audit(self, action: str, agent_id: str, rationale: str) -> None:
        self.audit_trail.append({
            "action": action,
            "agent_id": agent_id,
            "rationale": rationale,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "approved_by_human": None,
        })


# ─────────────────────────────────────────
# 변칙 감지기: 통계적 + 도메인 규칙 하이브리드
# ─────────────────────────────────────────

class AnomalyDetector:
    """
    Z-Score 기반 통계 감지 + 도메인 임계값 규칙을 결합한 변칙 감지기.
    슬라이딩 윈도우 베이스라인에서 실시간 이상 신호를 추출한다.
    """

    THRESHOLDS: dict[str, dict] = {
        "vibration_hz":       {"warn": 2.5,  "critical": 8.0,   "unit": "Hz"},
        "power_watts":        {"warn": 500.0, "critical": 2000.0,"unit": "W"},
        "co2_ppm":            {"warn": 1000,  "critical": 5000,  "unit": "ppm"},
        "thermal_celsius":    {"warn": 37.5,  "critical": 42.0,  "unit": "°C"},
    }
    ZSCORE_CRITICAL = 3.5
    ZSCORE_WARN     = 2.5

    def __init__(self, baseline_window: int = 200):
        self._baseline: dict[str, list[float]] = {k: [] for k in self.THRESHOLDS}
        self._window = baseline_window

    def _update_baseline(self, key: str, value: float) -> None:
        buf = self._baseline[key]
        buf.append(value)
        if len(buf) > self._window:
            buf.pop(0)

    def _zscore(self, key: str, value: float) -> float:
        buf = self._baseline[key]
        if len(buf) < 10:
            return 0.0
        mu, sigma = np.mean(buf), np.std(buf)
        return abs((value - mu) / sigma) if sigma > 1e-9 else 0.0

    def analyze_sensor(self, reading: SensorReading) -> list[AnomalyFlag]:
        flags: list[AnomalyFlag] = []
        checks = {
            "vibration_hz":    (reading.vibration_hz,    AnomalyType.MICRO_VIBRATION),
            "power_watts":     (reading.power_watts,     AnomalyType.POWER_LEAKAGE),
            "co2_ppm":         (reading.co2_ppm,         AnomalyType.CO2_SPIKE),
            "thermal_celsius": (reading.thermal_celsius, AnomalyType.THERMAL_ANOMALY),
        }

        for key, (value, anomaly_type) in checks.items():
            self._update_baseline(key, value)
            thresh = self.THRESHOLDS[key]
            z = self._zscore(key, value)

            if value >= thresh["critical"] or z >= self.ZSCORE_CRITICAL:
                severity = "CRITICAL"
                exceeded = value - thresh["critical"]
            elif value >= thresh["warn"] or z >= self.ZSCORE_WARN:
                severity = "HIGH"
                exceeded = value - thresh["warn"]
            else:
                continue

            flags.append(AnomalyFlag(
                flag_type=anomaly_type,
                severity=severity,
                raw_value=value,
                threshold_exceeded_by=max(exceeded, 0.0),
            ))
            logger.warning(
                "[ANOMALY] %s | %s | value=%.2f | z=%.2f | severity=%s",
                anomaly_type.value, reading.sensor_id, value, z, severity
            )

        return flags


# ─────────────────────────────────────────
# 데이터 융합 ETL 파이프라인
# ─────────────────────────────────────────

class DataFusionPipeline:
    """
    GEOINT / SIGINT-IoT / OSINT 스트림을 실시간으로 병합하여
    SubjectEntity를 생성하고 우선순위를 결정한다.

    신뢰도 가중치:
      GEOINT  → 0.40
      SIGINT  → 0.35
      OSINT   → 0.25
    """

    SOURCE_WEIGHTS = {"geoint": 0.40, "sigint": 0.35, "osint": 0.25}

    def __init__(self):
        self._detector = AnomalyDetector()
        self._entity_registry: dict[str, SubjectEntity] = {}

    def _ingest_geoint(self, frame: GEOINTFrame, entity: SubjectEntity) -> float:
        entity.raw_sources["geoint"] = {
            "satellite_id": frame.satellite_id,
            "thermal_celsius": frame.thermal_signature_celsius,
            "resolution_m": frame.resolution_m,
        }
        temp_delta = abs(frame.thermal_signature_celsius - 36.8)
        confidence = max(0.0, 1.0 - temp_delta / 10.0)
        return min(confidence, 1.0)

    def _ingest_sigint(
        self, readings: list[SensorReading], entity: SubjectEntity
    ) -> float:
        if not readings:
            return 0.0

        all_flags: list[AnomalyFlag] = []
        for r in readings:
            flags = self._detector.analyze_sensor(r)
            all_flags.extend(flags)
        entity.anomaly_flags.extend(all_flags)

        critical_count = sum(1 for f in all_flags if f.severity == "CRITICAL")
        high_count     = sum(1 for f in all_flags if f.severity == "HIGH")
        confidence = min(1.0, (critical_count * 0.4) + (high_count * 0.2))

        entity.raw_sources["sigint"] = {
            "sensor_count": len(readings),
            "anomaly_flags": [f.flag_type.value for f in all_flags],
        }
        return confidence

    def _ingest_osint(self, records: list[OSINTRecord], entity: SubjectEntity) -> float:
        DISTRESS_KEYWORDS = {
            "ko": ["살려", "도움", "갇혔", "못나", "무너", "숨이"],
            "en": ["help", "trapped", "stuck", "can't breathe", "collapse"],
        }
        score = 0.0
        for rec in records:
            keywords = DISTRESS_KEYWORDS.get(rec.language, DISTRESS_KEYWORDS["en"])
            hit = sum(1 for kw in keywords if kw in rec.raw_text.lower())
            score += min(1.0, hit * 0.25)

        confidence = min(1.0, score / max(len(records), 1))
        if confidence > 0.3:
            entity.anomaly_flags.append(AnomalyFlag(
                flag_type=AnomalyType.OSINT_DISTRESS,
                severity="HIGH" if confidence > 0.6 else "MEDIUM",
                raw_value=confidence,
                threshold_exceeded_by=confidence - 0.3,
            ))
        return confidence

    def _determine_priority(self, entity: SubjectEntity) -> PriorityClass:
        critical_flags = [f for f in entity.anomaly_flags if f.severity == "CRITICAL"]
        high_flags     = [f for f in entity.anomaly_flags if f.severity == "HIGH"]

        if entity.confidence_score >= 0.85 or len(critical_flags) >= 2:
            return PriorityClass.CRITICAL
        if entity.confidence_score >= 0.65 or len(critical_flags) >= 1:
            return PriorityClass.HIGH
        if entity.confidence_score >= 0.40 or len(high_flags) >= 2:
            return PriorityClass.MEDIUM
        if entity.confidence_score >= 0.20:
            return PriorityClass.LOW
        return PriorityClass.UNCLASSIFIED

    async def fuse(
        self,
        geoint: Optional[GEOINTFrame],
        sigint: list[SensorReading],
        osint: list[OSINTRecord],
        location: Optional[GeoLocation] = None,
    ) -> SubjectEntity:
        """세 소스를 병렬 처리한 뒤 가중 평균으로 통합 신뢰도를 계산한다."""
        entity = SubjectEntity(geolocation=location)

        geo_conf, sig_conf, osin_conf = await asyncio.gather(
            asyncio.to_thread(self._ingest_geoint, geoint, entity) if geoint
                else asyncio.coroutine(lambda: 0.0)(),
            asyncio.to_thread(self._ingest_sigint, sigint, entity),
            asyncio.to_thread(self._ingest_osint, osint, entity),
        )

        w = self.SOURCE_WEIGHTS
        entity.confidence_score = round(
            w["geoint"] * geo_conf +
            w["sigint"] * sig_conf +
            w["osint"]  * osin_conf,
            4,
        )
        entity.priority_class = self._determine_priority(entity)
        entity.add_audit(
            action="DATA_FUSION_COMPLETE",
            agent_id="fusion_pipeline_v2",
            rationale=(
                f"Weighted confidence: GEOINT={geo_conf:.2f} "
                f"SIGINT={sig_conf:.2f} OSINT={osin_conf:.2f} "
                f"-> total={entity.confidence_score:.4f}"
            ),
        )

        self._entity_registry[entity.entity_id] = entity
        logger.info(
            "[FUSION] entity=%s priority=%s confidence=%.4f flags=%d",
            entity.entity_id[:8],
            entity.priority_class.value,
            entity.confidence_score,
            len(entity.anomaly_flags),
        )
        return entity

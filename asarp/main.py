"""
A-SARP: 전체 OODA 루프 통합 실행
파일: asarp/main.py
"""

import asyncio
import logging
from datetime import datetime

from asarp.detect.fusion_pipeline import (
    DataFusionPipeline,
    GEOINTFrame,
    GeoLocation,
    OSINTRecord,
    SensorReading,
)
from asarp.direct.guardrails import EthicalGuardrailEngine, HumanApprovalInterface
from asarp.predict.mc_simulation import MonteCarloEngine, ScenarioParameters

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)


async def main():
    print("=" * 60)
    print("  A-SARP OODA Loop -- 도시 재난 대응 시뮬레이션")
    print("=" * 60)

    # ── DETECT: 다중 소스 데이터 융합 ──────────────────────
    pipeline = DataFusionPipeline()

    geoint = GEOINTFrame(
        satellite_id="KPF-3B",
        thermal_signature_celsius=37.1,
        resolution_m=0.5,
    )
    sensors = [
        SensorReading(
            sensor_id="S-001",
            vibration_hz=6.2,
            power_watts=1800.0,
            co2_ppm=3200,
            thermal_celsius=37.1,
            timestamp_utc=datetime.utcnow(),
        ),
    ]
    texts = [
        OSINTRecord("KakaoTalk", "살려주세요 천장이 내려오고 있어요 먼지가 너무 많아서", "ko"),
        OSINTRecord("Twitter",   "trapped in building B floor 2 ceiling cracking help", "en"),
    ]
    location = GeoLocation(lat=37.5665, lon=126.9780, alt_m=12.0, accuracy_m=8.0)

    entity = await pipeline.fuse(geoint, sensors, texts, location)

    print(f"\n[DETECT] Entity: {entity.entity_id[:8]}...")
    print(f"  Priority   : {entity.priority_class.value}")
    print(f"  Confidence : {entity.confidence_score:.4f}")
    print(f"  Anomalies  : {[f.flag_type.value for f in entity.anomaly_flags]}")

    # ── PREDICT: 몬테카를로 시뮬레이션 ─────────────────────
    params = ScenarioParameters(
        collapse_risk=(3.0, 2.0),
        void_probability=0.45,
        drone_availability=0.75,
    )
    mc = MonteCarloEngine(n_simulations=1_000_000)
    report = mc.run(params)

    print(f"\n[PREDICT] Monte Carlo (n=1,000,000)")
    print(f"  Optimal COA : {report.optimal_coa_label}")
    print(f"  Success Rate: {report.success_rate:.1%}")
    print(f"  Rescue Time : p50={report.percentile_rescue_time['p50']:.0f}min")
    print(f"  Survival P  : {report.survival_prob_given_success:.1%}")
    print(f"  Rationale   : {report.rationale}")

    # ── DIRECT: 가드레일 + 인간 승인 ───────────────────────
    proposed_action = {
        "action_type":    "RESCUE",
        "teams_assigned":  2,
        "drones_assigned": 3,
        "target_coa":      report.optimal_coa_id,
    }
    guardrail = EthicalGuardrailEngine()
    policy = guardrail.check(
        proposed_action,
        entity_confidence=entity.confidence_score,
        collapse_risk=params.collapse_risk[0] / 10,
        human_approval_obtained=False,
    )

    print(f"\n[DIRECT] Policy Check: {'PASSED' if policy.passed else 'BLOCKED'}")
    if not policy.passed:
        print(f"  Violations: {[v.value for v in policy.violations]}")

    if report.human_approval_required:
        hitl = HumanApprovalInterface()
        req = hitl.request_approval(
            entity_id=entity.entity_id,
            action_type=proposed_action["action_type"],
            risk_level="HIGH",
            simulation_report={
                "success_rate": report.success_rate,
                "rationale":    report.rationale,
            },
        )
        status = "GRANTED" if req.approved_by else "DENIED"
        print(f"\n[HITL] Approval: {status}")


if __name__ == "__main__":
    asyncio.run(main())

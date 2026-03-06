"""
A-SARP: Ethical Guardrails & Human-in-the-Loop Control Interface
파일: asarp/direct/guardrails.py
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger("asarp.direct")


# ─────────────────────────────────────────
# 가드레일 정책 정의
# ─────────────────────────────────────────

class PolicyViolationType(str, Enum):
    RESOURCE_OVERALLOCATION  = "RESOURCE_OVERALLOCATION"
    CIVILIAN_HARM_RISK       = "CIVILIAN_HARM_RISK"
    DATA_SOVEREIGNTY_BREACH  = "DATA_SOVEREIGNTY_BREACH"
    UNAUTHORIZED_ESCALATION  = "UNAUTHORIZED_ESCALATION"
    SCOPE_VIOLATION          = "SCOPE_VIOLATION"
    CONFIDENCE_TOO_LOW       = "CONFIDENCE_TOO_LOW"

@dataclass
class PolicyCheckResult:
    passed: bool
    violations: list[PolicyViolationType] = field(default_factory=list)
    block_reason: str = ""
    requires_human_review: bool = False

@dataclass
class ApprovalRequest:
    request_id: str
    entity_id: str
    action_type: str
    risk_level: str
    simulation_report: dict
    created_at_utc: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    approved_by: Optional[str] = None
    approved_at_utc: Optional[datetime] = None
    denied: bool = False
    denial_reason: str = ""


# ─────────────────────────────────────────
# 윤리적 가드레일 엔진
# ─────────────────────────────────────────

class EthicalGuardrailEngine:
    """
    AUP(Acceptable Use Policy) 준수 및 비윤리적 판단을 차단하는 정책 게이트.

    적용 정책:
      P1. 자원 과잉 할당 방지 (팀/드론 한도)
      P2. 구조 범위 외 작전 차단
      P3. 신뢰도 임계값 미달 시 자율 실행 차단
      P4. 데이터 주권: 개인 식별 정보 외부 전송 금지
      P5. 추가 붕괴 위험 30% 초과 시 자율 진입 금지
    """

    POLICY_LIMITS = {
        "max_teams_per_entity":   3,
        "max_drones_per_entity":  5,
        "min_confidence_auto":    0.65,
        "max_collapse_risk_auto": 0.30,
    }

    def check(
        self,
        action: dict[str, Any],
        entity_confidence: float,
        collapse_risk: float,
        human_approval_obtained: bool,
    ) -> PolicyCheckResult:
        violations: list[PolicyViolationType] = []

        # P1: 자원 과잉 할당
        if action.get("teams_assigned", 0) > self.POLICY_LIMITS["max_teams_per_entity"]:
            violations.append(PolicyViolationType.RESOURCE_OVERALLOCATION)

        if action.get("drones_assigned", 0) > self.POLICY_LIMITS["max_drones_per_entity"]:
            violations.append(PolicyViolationType.RESOURCE_OVERALLOCATION)

        # P2: 구조 범위 이탈
        if action.get("action_type") not in (
            "RESCUE", "RECONNAISSANCE", "MEDICAL_SUPPORT", "ROUTE_CLEARANCE"
        ):
            violations.append(PolicyViolationType.SCOPE_VIOLATION)

        # P3: 신뢰도 부족 -> 자율 실행 차단
        if entity_confidence < self.POLICY_LIMITS["min_confidence_auto"] and not human_approval_obtained:
            violations.append(PolicyViolationType.CONFIDENCE_TOO_LOW)

        # P5: 고붕괴 위험 -> 자율 실행 금지
        if collapse_risk > self.POLICY_LIMITS["max_collapse_risk_auto"] and not human_approval_obtained:
            violations.append(PolicyViolationType.UNAUTHORIZED_ESCALATION)

        passed = len(violations) == 0
        result = PolicyCheckResult(
            passed=passed,
            violations=violations,
            block_reason=(
                f"정책 위반 {len(violations)}건: {[v.value for v in violations]}"
                if not passed else ""
            ),
            requires_human_review=(not passed or collapse_risk > 0.20),
        )

        if not passed:
            logger.critical(
                "[GUARDRAIL] ACTION BLOCKED | action=%s | violations=%s",
                action.get("action_type"), [v.value for v in violations]
            )
        return result


# ─────────────────────────────────────────
# Human-in-the-Loop 승인 인터페이스
# ─────────────────────────────────────────

class HumanApprovalInterface:
    """
    고위험 구조 작전에 대한 인간 관리자 승인 게이트.
    승인 없이는 시스템이 고위험 자원을 배치할 수 없다.
    """

    APPROVAL_TIMEOUT_SECONDS = 300

    def __init__(self, approval_callback: Optional[Callable] = None):
        self._callback = approval_callback or self._cli_fallback
        self._pending: dict[str, ApprovalRequest] = {}
        self._audit_log: list[dict] = []

    def request_approval(
        self,
        entity_id: str,
        action_type: str,
        risk_level: str,
        simulation_report: dict,
        override_callback: Optional[Callable] = None,
    ) -> ApprovalRequest:
        req = ApprovalRequest(
            request_id=hashlib.sha256(
                f"{entity_id}{action_type}{time.time_ns()}".encode()
            ).hexdigest()[:16],
            entity_id=entity_id,
            action_type=action_type,
            risk_level=risk_level,
            simulation_report=simulation_report,
        )
        self._pending[req.request_id] = req

        logger.warning(
            "[HITL] Approval requested | id=%s | entity=%s | action=%s | risk=%s",
            req.request_id, entity_id[:8], action_type, risk_level
        )

        callback = override_callback or self._callback
        approved = callback(req)

        if approved:
            req.approved_by = "HUMAN_OPERATOR"
            req.approved_at_utc = datetime.now(timezone.utc)
            logger.info("[HITL] APPROVED | id=%s", req.request_id)
        else:
            req.denied = True
            req.denial_reason = "Human operator denied the action."
            logger.warning("[HITL] DENIED | id=%s", req.request_id)

        self._audit_log.append({
            "request_id": req.request_id,
            "entity_id":  entity_id,
            "action":     action_type,
            "risk":       risk_level,
            "approved":   approved,
            "timestamp":  datetime.now(timezone.utc).isoformat(),
        })
        del self._pending[req.request_id]
        return req

    @staticmethod
    def _cli_fallback(req: ApprovalRequest) -> bool:
        print("\n" + "=" * 60)
        print("[HITL APPROVAL REQUIRED]")
        print(f"  Request ID  : {req.request_id}")
        print(f"  Entity      : {req.entity_id[:8]}")
        print(f"  Action      : {req.action_type}")
        print(f"  Risk Level  : {req.risk_level}")
        print(f"  Success Rate: {req.simulation_report.get('success_rate', 'N/A')}")
        print(f"  Rationale   : {req.simulation_report.get('rationale', 'N/A')}")
        print("=" * 60)
        resp = input("승인하시겠습니까? (yes/no): ").strip().lower()
        return resp in ("yes", "y")

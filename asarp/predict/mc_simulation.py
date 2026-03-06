"""
A-SARP: Digital Twin & Monte Carlo Simulation Engine
파일: asarp/predict/mc_simulation.py
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np
from scipy.stats import beta, expon, norm

logger = logging.getLogger("asarp.predict")


# ─────────────────────────────────────────
# 시나리오 파라미터 모델
# ─────────────────────────────────────────

@dataclass
class ScenarioParameters:
    """
    시뮬레이션 불확실성 파라미터.
    각 값은 (mean, std) 또는 분포 파라미터로 표현.
    """
    wind_speed_ms:        tuple[float, float] = (5.0, 3.0)
    rain_mm_per_hr:       tuple[float, float] = (2.0, 5.0)
    temperature_celsius:  tuple[float, float] = (15.0, 8.0)
    collapse_risk:        tuple[float, float] = (0.25, 0.15)
    structural_integrity: tuple[float, float] = (0.60, 0.20)
    drone_availability:   float = 0.80
    team_size_range:      tuple[int, int] = (4, 12)
    baseline_survival_h:  tuple[float, float] = (48.0, 12.0)
    void_probability:     float = 0.35
    approach_distance_m:  tuple[float, float] = (120.0, 40.0)
    debris_density:       tuple[float, float] = (0.5, 0.2)


class SimulationResult(NamedTuple):
    """단일 시뮬레이션 실행 결과"""
    success: bool
    rescue_time_minutes: float
    survival_probability: float
    approach_route_id: int
    drone_used: bool
    team_size: int
    additional_collapse_occurred: bool


@dataclass
class MonteCarloReport:
    n_simulations: int
    success_rate: float
    mean_rescue_time_min: float
    std_rescue_time_min: float
    optimal_coa_id: int
    optimal_coa_label: str
    coa_success_rates: dict[str, float]
    percentile_rescue_time: dict[str, float]
    survival_prob_given_success: float
    void_detection_rate: float
    human_approval_required: bool
    rationale: str


# ─────────────────────────────────────────
# 몬테카를로 시뮬레이션 엔진
# ─────────────────────────────────────────

class MonteCarloEngine:
    """
    100만 회 시나리오 시뮬레이션으로 최적 구조 행동 방침(COA)을 도출한다.

    COA (Course of Action):
      0 -> 직접 진입 (Direct Entry)
      1 -> 우회 접근 (Flank Approach)
      2 -> 지하 공동 경유 (Subsurface Void Route)
    """

    COA_LABELS = {
        0: "Direct Entry",
        1: "Flank Approach",
        2: "Subsurface Void Route",
    }
    COA_BASE_RISK = {0: 0.30, 1: 0.15, 2: 0.20}
    COA_BASE_TIME = {0: 45.0, 1: 70.0, 2: 55.0}

    def __init__(self, n_simulations: int = 1_000_000, seed: int = 42):
        self._n = n_simulations
        self._rng = np.random.default_rng(seed)
        logger.info("MonteCarloEngine initialized | n=%d", n_simulations)

    def _sample_environment(self, params: ScenarioParameters) -> dict[str, np.ndarray]:
        n = self._n
        return {
            "wind":        norm.rvs(*params.wind_speed_ms,       size=n, random_state=self._rng),
            "rain":        expon.rvs(scale=params.rain_mm_per_hr[0], size=n, random_state=self._rng),
            "temp":        norm.rvs(*params.temperature_celsius, size=n, random_state=self._rng),
            "collapse":    beta.rvs(*params.collapse_risk,        size=n, random_state=self._rng),
            "integrity":   self._rng.normal(*params.structural_integrity, size=n).clip(0, 1),
            "debris":      self._rng.normal(*params.debris_density,       size=n).clip(0, 1),
            "distance":    self._rng.normal(*params.approach_distance_m,  size=n).clip(20, 500),
            "survival_h":  self._rng.normal(*params.baseline_survival_h,  size=n).clip(1, 168),
            "void_exists": self._rng.random(n) < params.void_probability,
            "drone_ok":    self._rng.random(n) < params.drone_availability,
            "team_size":   self._rng.integers(*params.team_size_range,    size=n),
        }

    def _evaluate_coa(
        self,
        coa_id: int,
        env: dict[str, np.ndarray],
        params: ScenarioParameters,
    ) -> np.ndarray:
        """
        각 COA의 성공 확률과 구조 시간을 벡터 연산으로 일괄 계산한다.
        반환: (N, 4) 배열 [success, rescue_min, survival_prob, collapse_flag]
        """
        n = self._n
        base_risk = self.COA_BASE_RISK[coa_id]
        base_time = self.COA_BASE_TIME[coa_id]

        weather_penalty = (
            (env["wind"] / 30.0).clip(0, 1) * 0.10 +
            (env["rain"] / 50.0).clip(0, 1) * 0.15
        )
        debris_penalty = env["debris"] * 0.25
        collapse_event = env["collapse"] > (1 - base_risk)

        if coa_id == 2:
            void_bonus = np.where(env["void_exists"], -0.15, 0.50)
        else:
            void_bonus = np.zeros(n)

        drone_bonus = np.where(env["drone_ok"], -0.08, 0.05)
        team_factor = 1.0 - np.abs(env["team_size"] - 8) * 0.02

        total_risk = (base_risk + weather_penalty + debris_penalty
                      + void_bonus + drone_bonus).clip(0, 1)
        success = self._rng.random(n) > total_risk

        time_scale = (
            1.0
            + (env["distance"] / 200.0) * 0.5
            + env["debris"] * 0.4
            + weather_penalty * 2.0
            - np.where(env["drone_ok"], 0.15, 0.0)
        ) / team_factor.clip(0.5, 1.5)

        rescue_time = (base_time * time_scale * self._rng.lognormal(0, 0.1, n)).clip(10, 480)
        rescue_time = np.where(success, rescue_time, np.nan)

        survival_margin = env["survival_h"] * 60 - rescue_time
        survival_prob = np.where(
            success,
            (1.0 / (1.0 + np.exp(-survival_margin / 120.0))),
            0.0,
        )

        return np.column_stack([
            success.astype(float),
            np.nan_to_num(rescue_time, nan=480.0),
            survival_prob,
            collapse_event.astype(float),
        ])

    def run(self, params: ScenarioParameters) -> MonteCarloReport:
        logger.info("Monte Carlo simulation start | n=%d", self._n)
        env = self._sample_environment(params)

        results: dict[int, np.ndarray] = {}
        for coa_id in self.COA_LABELS:
            results[coa_id] = self._evaluate_coa(coa_id, env, params)

        coa_stats: dict[int, dict] = {}
        for coa_id, res in results.items():
            success_mask = res[:, 0].astype(bool)
            success_rate = success_mask.mean()
            rescue_times = res[success_mask, 1]

            coa_stats[coa_id] = {
                "success_rate":  success_rate,
                "mean_time_min": float(rescue_times.mean()) if len(rescue_times) else 480.0,
                "p10_time":      float(np.percentile(rescue_times, 10)) if len(rescue_times) else 480.0,
                "p50_time":      float(np.percentile(rescue_times, 50)) if len(rescue_times) else 480.0,
                "p90_time":      float(np.percentile(rescue_times, 90)) if len(rescue_times) else 480.0,
                "survival_prob": float(res[success_mask, 2].mean()) if len(rescue_times) else 0.0,
                "collapse_rate": float(res[:, 3].mean()),
            }

        optimal_coa = max(
            coa_stats,
            key=lambda k: coa_stats[k]["success_rate"] * coa_stats[k]["survival_prob"],
        )
        opt = coa_stats[optimal_coa]
        overall_success_rate = opt["success_rate"]

        human_approval = (
            opt["collapse_rate"] > 0.30 or
            overall_success_rate < 0.50 or
            optimal_coa == 2
        )

        report = MonteCarloReport(
            n_simulations=self._n,
            success_rate=round(overall_success_rate, 4),
            mean_rescue_time_min=round(opt["mean_time_min"], 2),
            std_rescue_time_min=round(opt["p90_time"] - opt["p10_time"], 2),
            optimal_coa_id=optimal_coa,
            optimal_coa_label=self.COA_LABELS[optimal_coa],
            coa_success_rates={
                self.COA_LABELS[k]: round(v["success_rate"], 4)
                for k, v in coa_stats.items()
            },
            percentile_rescue_time={
                "p10": round(opt["p10_time"], 2),
                "p50": round(opt["p50_time"], 2),
                "p90": round(opt["p90_time"], 2),
            },
            survival_prob_given_success=round(opt["survival_prob"], 4),
            void_detection_rate=round(float(env["void_exists"].mean()), 4),
            human_approval_required=human_approval,
            rationale=(
                f"COA {optimal_coa} ({self.COA_LABELS[optimal_coa]}) 선택: "
                f"성공률 {overall_success_rate:.1%}, "
                f"생존 확률 {opt['survival_prob']:.1%}, "
                f"중위 구조 시간 {opt['p50_time']:.0f}분. "
                f"{'인간 승인 필요 (붕괴 위험 또는 지하 경로)' if human_approval else '자율 실행 가능'}"
            ),
        )

        logger.info(
            "[MC] optimal_coa=%s success=%.2f%% rescue_p50=%.0fmin approval=%s",
            report.optimal_coa_label, report.success_rate * 100,
            report.percentile_rescue_time["p50"], report.human_approval_required,
        )
        return report

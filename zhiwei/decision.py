"""确定性维保决策引擎。

风险概率、严重度、订单紧急度、停机成本和处置时长由代码计算；
LLM 只接收计算结果并转述，不参与算术。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from .config import BusinessParams


@dataclass(frozen=True)
class DecisionInputs:
    risk: float
    severity_score: float
    order_urgency: float
    downtime_cost_per_hour: float
    estimated_hours: float
    horizon_hours: float
    defer_hours: float = 1.5
    batch_value: float = 8000.0
    hours_per_lot: float = 0.5
    rework_recovery_ratio: float = 0.6
    baseline_defect_rate: float = 0.0664
    emergency_multiplier: float = 1.3
    repair_effectiveness: float = 0.7
    urgency_penalty: float = 12000.0

    def normalized(self) -> "DecisionInputs":
        return DecisionInputs(
            risk=min(1.0, max(0.0, float(self.risk))),
            severity_score=min(1.0, max(0.0, float(self.severity_score))),
            order_urgency=min(1.0, max(0.0, float(self.order_urgency))),
            downtime_cost_per_hour=max(0.0, float(self.downtime_cost_per_hour)),
            estimated_hours=max(0.05, float(self.estimated_hours)),
            horizon_hours=max(0.5, float(self.horizon_hours)),
            defer_hours=max(0.0, min(float(self.defer_hours), self.horizon_hours)),
            batch_value=max(0.0, float(self.batch_value)),
            hours_per_lot=max(0.01, float(self.hours_per_lot)),
            rework_recovery_ratio=min(1.0, max(0.0, float(self.rework_recovery_ratio))),
            baseline_defect_rate=min(1.0, max(0.0, float(self.baseline_defect_rate))),
            emergency_multiplier=max(1.0, float(self.emergency_multiplier)),
            repair_effectiveness=min(1.0, max(0.0, float(self.repair_effectiveness))),
            urgency_penalty=max(0.0, float(self.urgency_penalty)),
        )


def evaluate_decisions(inputs: DecisionInputs) -> dict:
    """比较 A 立即检修、B 延时检修、C 继续生产三种方案。"""

    x = inputs.normalized()
    loss_per_bad_batch = x.batch_value * (1.0 - x.rework_recovery_ratio)
    residual_risk = max(
        x.baseline_defect_rate,
        x.risk * (1.0 - x.repair_effectiveness),
    )
    severity_exposure = 1.0 + 0.25 * x.severity_score

    # A：立即非计划停机，交期风险最小。
    a_downtime = x.downtime_cost_per_hour * x.estimated_hours * x.emergency_multiplier
    a_delay_risk = x.urgency_penalty * x.order_urgency * min(1.0, x.estimated_hours / x.horizon_hours)
    a_remaining_lots = max(0.0, x.horizon_hours - x.estimated_hours) / x.hours_per_lot
    a_quality = a_remaining_lots * x.baseline_defect_rate * loss_per_bad_batch
    a_cost = a_downtime + a_delay_risk + a_quality

    # B：延时期间继续暴露风险，之后按计划停机。
    b_delay_text = f"继续生产 {x.defer_hours:g} 小时后检修"
    exposed_risk = min(1.0, x.risk * severity_exposure)
    b_delay_risk = x.urgency_penalty * x.order_urgency * min(
        1.0,
        (x.defer_hours + x.estimated_hours) / x.horizon_hours,
    )
    b_before_lots = x.defer_hours / x.hours_per_lot
    b_after_lots = max(0.0, x.horizon_hours - x.defer_hours - x.estimated_hours) / x.hours_per_lot
    b_quality = (
        b_before_lots * exposed_risk * loss_per_bad_batch
        + b_after_lots * residual_risk * loss_per_bad_batch
    )
    b_downtime = x.downtime_cost_per_hour * x.estimated_hours
    b_cost = b_downtime + b_delay_risk + b_quality

    # C：不停机，承担整个窗口的质量与严重度暴露。
    c_risk = min(1.0, x.risk * severity_exposure)
    c_lots = x.horizon_hours / x.hours_per_lot
    c_quality = c_lots * c_risk * loss_per_bad_batch
    c_cost = c_quality

    options = [
        {
            "id": "A",
            "name": "立即停机检修",
            "expected_cost": round(a_cost, 1),
            "quality_loss": round(a_quality, 1),
            "downtime_cost": round(a_downtime, 1),
            "delay_risk_cost": round(a_delay_risk, 1),
            "downtime_hours": round(x.estimated_hours, 2),
            "residual_risk": round(residual_risk, 4),
            "note": "立即隔离风险；非计划停机成本按系数上浮",
        },
        {
            "id": "B",
            "name": b_delay_text,
            "expected_cost": round(b_cost, 1),
            "quality_loss": round(b_quality, 1),
            "downtime_cost": round(b_downtime, 1),
            "delay_risk_cost": round(b_delay_risk, 1),
            "downtime_hours": round(x.estimated_hours, 2),
            "residual_risk": round(residual_risk, 4),
            "note": f"延迟窗口风险暴露 {exposed_risk:.1%}；按标准停机成本计",
        },
        {
            "id": "C",
            "name": "不停机，生产到班次结束",
            "expected_cost": round(c_cost, 1),
            "quality_loss": round(c_quality, 1),
            "downtime_cost": 0.0,
            "delay_risk_cost": 0.0,
            "downtime_hours": 0.0,
            "residual_risk": round(c_risk, 4),
            "note": "不承担停机成本，承担完整风险窗口的质量损失",
        },
    ]
    ranked = sorted(options, key=lambda option: option["expected_cost"])
    best = ranked[0]
    return {
        "engine": "deterministic-python-v2",
        "llm_role": "仅解释，不参与计算或修改数值",
        "inputs": asdict(x),
        "options": ranked,
        "recommended": best["id"],
        "saving_vs_worst": round(ranked[-1]["expected_cost"] - best["expected_cost"], 1),
        "derived": {
            "loss_per_bad_batch": round(loss_per_bad_batch, 2),
            "residual_risk": round(residual_risk, 4),
            "severity_exposure": round(severity_exposure, 4),
        },
    }


def decision_from_business(
    *,
    risk: float,
    severity_score: float,
    order_urgency: float,
    estimated_hours: float,
    business: BusinessParams,
    baseline_defect_rate: float,
) -> dict:
    inputs = DecisionInputs(
        risk=risk,
        severity_score=severity_score,
        order_urgency=order_urgency,
        downtime_cost_per_hour=business.downtime_cost_per_hour,
        estimated_hours=estimated_hours,
        horizon_hours=business.shift_hours,
        defer_hours=min(1.5, business.shift_hours / 4),
        batch_value=business.batch_value,
        hours_per_lot=business.hours_per_lot,
        rework_recovery_ratio=business.rework_recovery_ratio,
        baseline_defect_rate=baseline_defect_rate,
        emergency_multiplier=business.emergency_stop_multiplier,
    )
    result = evaluate_decisions(inputs)
    result["disclaimer"] = "所有业务参数为演示假设值，结果仅用于模拟估算。"
    return result

"""智能体工具箱（真实 Python 工具 + 映射层、决策引擎、复测与审计）。

每个工具都是普通的 Python 函数，通过 LangGraph 节点被真实调用，
调用过程（参数、结果、耗时、重试次数）全部写入执行轨迹，
答辩现场可以直接看到"智能体真的在调工具"，而不是大模型把答案说出来。
"""

from __future__ import annotations

import json
import os
import time
import uuid
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from . import db
from .config import AgentParams, BusinessParams, DB_PATH, MAPPING_PATH, PATTERNS_PATH
from .decision import decision_from_business
from .data import RAW_DIR
from .explain import Contribution, Explainer
from .model import RiskModel, load_lots
from .mapping import ParameterComponentMapper, build_demo_mapping
from .patterns import PatternLibrary, build_pattern_library
from .rag import KnowledgeBase, strip_markdown

TOOL_DOCS = {
    "get_sensor_data": "查询指定批次最近一次工序信号快照，并计算相对训练分布的标准分偏差",
    "predict_failure": "调用工业风险预测模型，输出该批次出现质量异常的概率",
    "explain_failure": "调用可解释性模块，说明是哪些信号把风险推高",
    "lookup_component_mapping": "读取归因信号，查询参数部件映射并匹配异常模式",
    "search_maintenance_manual": "检索维修知识库（设备维护手册 / 点检 SOP / 安全规范）",
    "simulate_maintenance_decision": "模拟“立即检修 / 延时检修 / 继续生产”三种方案的期望代价",
    "create_work_order": "在业务数据库中真实新增一条维修工单",
    "verify_after_action": "对比处置前后风险并写入复测复盘记录",
}


class DemoFault(Exception):
    """用于演示"工具失败—自动重试"链路的可控故障。"""


@dataclass
class TraceStep:
    index: int
    node: str
    tool: str
    tool_doc: str
    args: dict
    ok: bool
    output: dict
    summary: str
    elapsed_ms: int
    attempt: int
    error: str | None = None

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Toolbox:
    """把模型、数据、知识库、数据库封装成智能体可调用的工具集合。"""

    model: RiskModel
    X_raw: pd.DataFrame
    X_proc: pd.DataFrame
    y: pd.Series
    ts: pd.Series
    lots: pd.DataFrame
    kb: KnowledgeBase
    explainer: Explainer
    mapper: ParameterComponentMapper | None = None
    patterns: PatternLibrary | None = None
    business: BusinessParams = field(default_factory=BusinessParams)
    params: AgentParams = field(default_factory=AgentParams)
    db_path: Path = DB_PATH
    trace: list[dict] = field(default_factory=list)
    run_id: str = field(default_factory=lambda: f"run-{uuid.uuid4().hex[:12]}")
    _attempts: dict[str, int] = field(default_factory=dict)

    # ------------------------------------------------------------------ 构建
    @classmethod
    def build(cls, raw_dir: Path | str = RAW_DIR) -> "Toolbox":
        from .data import load_processed

        model = RiskModel.load()
        X_raw, y, ts, pre = load_processed(raw_dir)
        lots = load_lots()
        kb = KnowledgeBase()
        explainer = Explainer(model, X_raw.loc[pre.train_index])
        if not MAPPING_PATH.exists():
            build_demo_mapping(model, MAPPING_PATH, top_n=AgentParams.top_n_mapping_features)
        mapper = ParameterComponentMapper(MAPPING_PATH)
        if not PATTERNS_PATH.exists():
            build_pattern_library(mapper.data, PATTERNS_PATH)
        patterns = PatternLibrary(PATTERNS_PATH)
        return cls(
            model=model,
            X_raw=X_raw,
            X_proc=X_raw,
            y=y,
            ts=ts,
            lots=lots,
            kb=kb,
            explainer=explainer,
            mapper=mapper,
            patterns=patterns,
            params=AgentParams(risk_threshold=model.threshold),
        )

    # ------------------------------------------------------------- 轨迹记录
    def _record(self, node: str, tool: str, args: dict, ok: bool, output: dict,
                summary: str, elapsed_ms: int, attempt: int, error: str | None = None) -> dict:
        step = TraceStep(
            index=len(self.trace) + 1,
            node=node,
            tool=tool,
            tool_doc=TOOL_DOCS.get(tool, ""),
            args=args,
            ok=ok,
            output=output,
            summary=summary,
            elapsed_ms=elapsed_ms,
            attempt=attempt,
            error=error,
        ).as_dict()
        self.trace.append(step)
        try:
            db.log_tool_call(
                run_id=self.run_id,
                step_index=step["index"],
                node=node,
                tool=tool,
                tool_doc=step["tool_doc"],
                args=args,
                output=output,
                summary=summary,
                elapsed_ms=elapsed_ms,
                attempt=attempt,
                ok=ok,
                error=error,
                path=self.db_path,
            )
        except Exception:
            # 审计落库失败不应遮蔽原始工具结果；调用仍保留在内存轨迹中。
            pass
        return step

    def _call(self, node: str, tool: str, args: dict, fn: Callable[[], tuple[dict, str]]) -> dict:
        """统一执行入口：计时、审计、可控故障注入（演示重试）。"""

        self._attempts[tool] = self._attempts.get(tool, 0) + 1
        attempt = self._attempts[tool]
        t0 = time.perf_counter()

        fail_once = os.getenv("ZHIWEI_DEMO_FAIL_FIRST_CALL", "").strip()
        if fail_once and fail_once in (tool, node) and attempt == 1:
            elapsed = int((time.perf_counter() - t0) * 1000)
            msg = f"{tool} 首次调用超时（演示用可控故障），已进入重试队列"
            self._record(node, tool, args, False, {}, msg, elapsed, attempt, msg)
            raise DemoFault(msg)

        try:
            output, summary = fn()
        except Exception as exc:  # noqa: BLE001 - 工具异常需要被图捕获以触发重试
            elapsed = int((time.perf_counter() - t0) * 1000)
            self._record(node, tool, args, False, {}, str(exc), elapsed, attempt, str(exc))
            raise
        elapsed = int((time.perf_counter() - t0) * 1000)
        self._record(node, tool, args, True, output, summary, elapsed, attempt)
        return output

    # ------------------------------------------------------------- 批次索引
    def _row_index(self, lot_id: str) -> int:
        hit = self.lots.loc[self.lots["lot_id"] == lot_id, "row_index"]
        if hit.empty:
            raise ValueError(f"未找到批次 {lot_id}")
        return int(hit.iloc[0])

    def lot_meta(self, lot_id: str) -> dict:
        row = self.lots.loc[self.lots["lot_id"] == lot_id].iloc[0]
        return {
            "lot_id": lot_id,
            "timestamp": str(row["timestamp"]),
            "y_true": int(row["y_true"]),
            "risk": float(row["risk"]),
            "split": row["split"],
        }

    def latest_lot_id(self) -> str:
        return str(self.lots.sort_values("timestamp").iloc[-1]["lot_id"])

    def top_risk_lot(self, window: int = 300) -> str:
        recent = self.lots.sort_values("timestamp").tail(window)
        return str(recent.sort_values("risk", ascending=False).iloc[0]["lot_id"])

    # --------------------------------------------------------------- 工具 1
    def get_sensor_data(self, lot_id: str, node: str = "fetch_sensor", top_k: int = 12) -> dict:
        row_index = self._row_index(lot_id)

        def run() -> tuple[dict, str]:
            row = self.X_raw.loc[row_index]
            z = (row - self.explainer.mean) / self.explainer.std
            z = z.reindex(self.model.feature_names).fillna(0.0)
            order = z.abs().sort_values(ascending=False).head(top_k)

            signals = [
                {
                    "feature": f,
                    "value": None if pd.isna(row[f]) else round(float(row[f]), 6),
                    "missing": bool(pd.isna(row[f])),
                    "z": round(float(z[f]), 3),
                    "group": self.model.preprocess.group_of(f),
                }
                for f in order.index
            ]
            group_max: dict[str, float] = {}
            for f in self.model.feature_names:
                g = self.model.preprocess.group_of(f)
                group_max[g] = max(group_max.get(g, 0.0), abs(float(z[f])))
            groups = sorted(
                ({"station": g, "max_abs_z": round(v, 3)} for g, v in group_max.items()),
                key=lambda d: -d["max_abs_z"],
            )[:6]

            output = {
                "lot_id": lot_id,
                "row_index": row_index,
                "timestamp": str(self.lots.loc[self.lots["lot_id"] == lot_id, "timestamp"].iloc[0]),
                "n_signals": int(self.X_raw.shape[1]),
                "missing_values": int(row.isna().sum()),
                "signals": signals,
                "stations": groups,
                "shifted_signals": sum(1 for s in signals if abs(s["z"]) >= 3),
            }
            summary = (
                f"读取批次 {lot_id} 的 {output['n_signals']} 路有效工艺信号（原始 591 路，已剔除常量变量）；"
                f"超过 3σ 的信号 {output['shifted_signals']} 路，"
                f"偏差最大的工序站为 {groups[0]['station']}（{groups[0]['max_abs_z']}σ）"
            )
            return output, summary

        return self._call(node, "get_sensor_data", {"lot_id": lot_id, "top_k": top_k}, run)

    # --------------------------------------------------------------- 工具 2
    def predict_failure(self, lot_id: str, node: str = "predict_failure") -> dict:
        row_index = self._row_index(lot_id)

        def run() -> tuple[dict, str]:
            risk_recomputed = float(self.model.predict_proba(self.X_raw.iloc[[row_index]])[0])
            thr = float(self.model.threshold)
            high = float(self.model.high_threshold)

            # 历史批次直接使用袋外评分：集成模型在训练集上仍有样本内乐观偏差，
            # 袋外评分才是"当时对未知批次会给出什么判断"的无偏估计。
            hist = self.lots.loc[self.lots["lot_id"] == lot_id, "risk"]
            risk = float(hist.iloc[0]) if not hist.empty else risk_recomputed
            level = "高" if risk >= high else ("中" if risk >= thr else "低")
            output = {
                "lot_id": lot_id,
                "risk": round(risk, 4),
                "risk_recomputed": round(risk_recomputed, 4),
                "risk_source": "out-of-fold（袋外评分）" if not hist.empty else "ensemble（实时集成推理）",
                "threshold": round(thr, 4),
                "high_threshold": round(high, 4),
                "level": level,
                "is_high": bool(risk >= thr),
                "model": f"{self.model.kind} × {len(self.model.estimators)} 集成",
                "dataset": "UCI SECOM",
            }
            summary = (
                f"模型判定该批次异常概率 {risk:.1%}"
                f"（触发阈值 {thr:.1%}，高优先级线 {high:.1%}）→ 风险等级：{level}"
            )
            return output, summary

        return self._call(node, "predict_failure", {"lot_id": lot_id}, run)

    # --------------------------------------------------------------- 工具 3
    def explain_failure(self, lot_id: str, node: str = "explain_failure") -> dict:
        row_index = self._row_index(lot_id)

        def run() -> tuple[dict, str]:
            contribs: list[Contribution] = self.explainer.contributions(
                self.X_raw, row_index, top_k=self.params.top_k_features
            )
            ranking = self.explainer.group_ranking(contribs)
            output = {
                "lot_id": lot_id,
                "backend": self.explainer.backend,
                "contributions": [asdict(c) for c in contribs],
                "station_ranking": [
                    {"station": g, "contribution": round(v, 4)} for g, v in ranking[:4]
                ],
                "suspected_station": ranking[0][0] if ranking else "工序站A",
            }
            positives = [c for c in contribs if c.shap_value > 0] or contribs
            top_txt = "；".join(
                f"{c.feature}({c.group}) {c.shap_value:+.2f}" for c in positives[:3]
            )
            summary = f"可解释性后端 {self.explainer.backend}，主要拉升风险的信号：{top_txt}"
            return output, summary

        return self._call(node, "explain_failure", {"lot_id": lot_id}, run)

    # --------------------------------------------------------------- 工具 4：映射与模式
    def lookup_component_mapping(
        self,
        lot_id: str,
        explanation: dict,
        node: str = "lookup_component_mapping",
    ) -> dict:
        """把归因信号转换为可能部件、核查清单和异常模式。"""

        if self.mapper is None or self.patterns is None:
            raise RuntimeError("映射层或异常模式库尚未加载")

        def run() -> tuple[dict, str]:
            station = explanation.get("suspected_station", "工序站A")
            mapping = self.mapper.resolve(
                explanation.get("contributions", []), station_hint=station
            )
            pattern = self.patterns.match(station, explanation.get("contributions", []))
            groups = mapping.get("parameter_groups") or []
            parameter_group = groups[0]["parameter_group"] if groups else "未分组参数"
            joint_query = self.patterns.joint_query(pattern, parameter_group)

            components = mapping.get("possible_components", [])
            pattern["possible_components"] = list(
                dict.fromkeys(
                    list(pattern.get("possible_components", []))
                    + [c["component"] for c in components]
                )
            )
            pattern["checklist"] = list(
                dict.fromkeys(list(pattern.get("checklist", [])) + mapping.get("checklist", []))
            )[:10]
            pattern["estimated_hours"] = max(
                float(pattern.get("estimated_hours", 1.0)),
                float(mapping.get("estimated_hours_max", 1.0)),
            )
            pattern["parameter_group"] = parameter_group
            pattern["mapping_verified"] = bool(mapping.get("verified"))

            output = {
                "lot_id": lot_id,
                "mapping": mapping,
                "pattern": pattern,
                "rag_query": joint_query,
            }
            comp_names = "、".join(c["component"] for c in components[:3]) or "无候选部件"
            summary = (
                f"映射状态：{mapping.get('status_label')}；"
                f"异常模式：{pattern.get('pattern_name')}（严重度 {pattern.get('severity')}）；"
                f"可能部件：{comp_names}"
            )
            return output, summary

        return self._call(
            node,
            "lookup_component_mapping",
            {"lot_id": lot_id, "top_features": [
                c.get("feature") for c in explanation.get("contributions", [])
            ]},
            run,
        )

    # --------------------------------------------------------------- 工具 5
    def search_maintenance_manual(
        self,
        query: "str | list[str]",
        node: str = "retrieve_manual",
        k: int | None = None,
    ) -> dict:
        """检索维修知识库。

        query 传字符串时做单条检索；传字符串列表时按多个「关注面」检索并合并，
        这样返回的依据能覆盖不同环节，而不是三条都来自同一份手册。
        """

        k = k or self.params.top_k_evidence

        def run() -> tuple[dict, str]:
            queries = [query] if isinstance(query, str) else list(query)
            hits = (
                self.kb.search(queries[0], k=k)
                if len(queries) == 1
                else self.kb.search_aspects(queries, k=k)
            )
            if not hits:
                raise LookupError(f"知识库未检索到与“{query}”相关条目")
            output = {
                "query": queries if len(queries) > 1 else queries[0],
                "aspects": len(queries),
                "backend": self.kb.backend,
                "evidence": [h.as_dict() for h in hits],
            }
            summary = "命中维修依据：" + "、".join(h.citation for h in hits)
            return output, summary

        return self._call(node, "search_maintenance_manual", {"query": query, "k": k}, run)

    # --------------------------------------------------------------- 工具 6：确定性决策
    def simulate_maintenance_decision(
        self,
        lot_id: str,
        risk: float | None = None,
        node: str = "simulate_decision",
        horizon_hours: float | None = None,
        pattern: dict | None = None,
        order_urgency: float | None = None,
        estimated_hours: float | None = None,
    ) -> dict:
        """以确定性 Python 代码比较 A/B/C 三种方案。

        输入包含风险概率、模式严重度、订单紧急度、停机成本与预计处置时长；
        输出包含完整输入审计值，LLM 只负责将结果转述为自然语言。
        """

        def run() -> tuple[dict, str]:
            p = float(
                risk
                if risk is not None
                else self.model.predict_proba(self.X_raw.iloc[[self._row_index(lot_id)]])[0]
            )
            b = self.business
            active_pattern = pattern or {
                "severity_score": 0.62,
                "estimated_hours": b.repair_hours,
                "pattern_name": "未匹配模式",
            }
            result = decision_from_business(
                risk=p,
                severity_score=float(active_pattern.get("severity_score", 0.62)),
                order_urgency=float(order_urgency if order_urgency is not None else b.order_urgency),
                estimated_hours=float(
                    estimated_hours
                    or active_pattern.get("estimated_hours")
                    or b.repair_hours
                ),
                business=b,
                baseline_defect_rate=float(self.y.mean()),
            )
            result.update(
                {
                    "lot_id": lot_id,
                    "risk": round(p, 4),
                    "horizon_hours": float(horizon_hours or b.shift_hours),
                    "pattern_id": active_pattern.get("pattern_id", ""),
                    "pattern_name": active_pattern.get("pattern_name", ""),
                    "severity": active_pattern.get("severity", ""),
                }
            )
            result["assumptions"] = {
                **b.__dict__,
                "baseline_defect_rate": round(float(self.y.mean()), 4),
                "repair_effectiveness": result["inputs"]["repair_effectiveness"],
                "delay_penalty": b.urgency_penalty,
                "delay_urgency": result["inputs"]["order_urgency"],
                "disclaimer": result["disclaimer"],
            }
            best = next(o for o in result["options"] if o["id"] == result["recommended"])
            summary = (
                f"确定性决策选中 {result['recommended']}「{best['name']}」，"
                f"期望代价 ¥{best['expected_cost']:,.0f}，"
                f"较最差方案节省 ¥{result['saving_vs_worst']:,.0f}"
            )
            return result, summary

        return self._call(
            node,
            "simulate_maintenance_decision",
            {
                "lot_id": lot_id,
                "risk": risk,
                "horizon_hours": horizon_hours,
                "pattern_id": (pattern or {}).get("pattern_id"),
                "order_urgency": order_urgency,
                "estimated_hours": estimated_hours,
            },
            run,
        )

    # --------------------------------------------------------------- 工具 7：工单
    def create_work_order(
        self,
        lot_id: str,
        action: str,
        station: str,
        priority: str = "中",
        approval_code: str | None = None,
        machine_id: str = "未绑定机台",
        pattern_id: str = "",
        pattern_name: str = "",
        severity: str = "",
        checklist: list[str] | None = None,
        disposition_plan: list[str] | None = None,
        owner: str = "设备维护组",
        spare_parts: str = "",
        risk: float | None = None,
        evidence: str = "",
        repair_hours: float | None = None,
        node: str = "create_work_order",
    ) -> dict:
        def run() -> tuple[dict, str]:
            wo = db.create_work_order(
                lot_id=lot_id,
                station=station,
                priority=priority,
                risk=float(risk or 0.0),
                action=action,
                approval_code=approval_code,
                machine_id=machine_id,
                pattern_id=pattern_id,
                pattern_name=pattern_name,
                severity=severity,
                checklist=checklist or [],
                disposition_plan=disposition_plan or [],
                owner=owner,
                spare_parts=spare_parts,
                evidence=evidence,
                repair_hours=float(repair_hours or self.business.repair_hours),
                path=self.db_path,
            )
            output = {
                "work_order": wo,
                "simulation_notice": wo.get("simulation_notice", "演示模拟工单"),
            }
            summary = (
                f"演示模拟工单已写入本地业务库：{wo['code']}｜批次 {lot_id}｜工序站 {station}｜"
                f"模式 {pattern_name or '-'}｜优先级 {priority}｜负责人 {owner}"
            )
            return output, summary

        return self._call(
            node,
            "create_work_order",
            {
                "lot_id": lot_id,
                "station": station,
                "priority": priority,
                "approval_code": approval_code,
                "pattern_id": pattern_id,
                "action": action,
            },
            run,
        )

    # --------------------------------------------------------------- 工具 8：复测
    def verify_after_action(
        self,
        work_order_code: str,
        *,
        after_lot_id: str = "",
        after_risk: float | None = None,
        note: str = "",
        node: str = "verify_after_action",
    ) -> dict:
        """比较工单处置前后风险，并生成可审计复盘记录。"""

        def run() -> tuple[dict, str]:
            wo = db.get_work_order(work_order_code, self.db_path)
            if not wo:
                raise KeyError(f"工单不存在：{work_order_code}")
            if after_lot_id:
                idx = self._row_index(after_lot_id)
                measured = float(self.model.predict_proba(self.X_raw.iloc[[idx]])[0])
                source = f"复测批次 {after_lot_id} 的集成模型评分"
            elif after_risk is not None:
                measured = float(after_risk)
                source = "人工录入的复测概率"
            else:
                raise ValueError("verify_after_action 需要 after_lot_id 或 after_risk")
            threshold = float(self.model.threshold)
            before = float(wo.get("before_risk") or wo["risk"])
            passed = measured <= threshold and measured < before
            reduction = 0.0 if before <= 0 else (before - measured) / before
            report = (
                f"演示模拟复盘：模拟处置前风险 {before:.1%}，模拟复测风险 {measured:.1%}，"
                f"绝对下降 {(before - measured) * 100:.1f} 个百分点，"
                f"相对下降 {reduction:.1%}；阈值 {threshold:.1%}；"
                f"结论：{'模拟复测通过' if passed else '模拟复测未通过，需继续观察或重新检修'}。"
                + (f" 备注：{note}" if note else "")
                + " 本记录仅用于演示，不代表真实维修效果。"
            )
            verified = db.verify_work_order(
                work_order_code,
                after_risk=measured,
                threshold=threshold,
                source=source,
                review_report=report,
                after_lot_id=after_lot_id,
                path=self.db_path,
            )
            output = {
                "work_order": verified,
                "comparison": {
                    "before_risk": round(before, 4),
                    "after_risk": round(measured, 4),
                    "absolute_reduction": round(before - measured, 4),
                    "relative_reduction": round(reduction, 4),
                    "threshold": round(threshold, 4),
                    "passed": passed,
                },
                "review_report": report,
            }
            return output, report

        return self._call(
            node,
            "verify_after_action",
            {
                "work_order_code": work_order_code,
                "after_lot_id": after_lot_id,
                "after_risk": after_risk,
            },
            run,
        )

    # -------------------------------------------------------- 便捷：整条链路
    def scan_recent(self, window: int = 300) -> dict:
        recent = self.lots.sort_values("timestamp").tail(window)
        high = recent[recent["risk"] >= self.model.threshold]
        return {
            "window": window,
            "n_lots": int(len(recent)),
            "n_high_risk": int(len(high)),
            "high_risk_lots": [
                {"lot_id": r["lot_id"], "risk": round(float(r["risk"]), 4), "timestamp": str(r["timestamp"])}
                for _, r in high.sort_values("risk", ascending=False).head(8).iterrows()
            ],
        }

    def trace_json(self) -> str:
        return json.dumps(self.trace, ensure_ascii=False, indent=2)

    def reset_trace(self) -> None:
        self.trace.clear()
        self._attempts.clear()
        self.run_id = f"run-{uuid.uuid4().hex[:12]}"


def evidence_text(evidence: list[dict], k: int = 2) -> str:
    return " ｜ ".join(
        f"{e['citation']}：{strip_markdown(e['text'], 120)}" for e in evidence[:k]
    )

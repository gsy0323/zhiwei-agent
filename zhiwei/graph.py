"""LangGraph 智能体：主 Agent + 工具编排 + 人工确认 + 失败重试 + 状态持久化。

图结构（与答辩用的执行轨迹一一对应）：

  parse_intent ─┬─ scan_stream ──────────────────────────────────────────┐
                └─ fetch_sensor → predict_failure → [风险分支]           │
                                                     ├─ 低风险 → low_risk_report
                                                     └─ 高风险 → explain_failure
                                                                  → lookup_component_mapping
                                                                  → retrieve_manual
                                                                  → simulate_decision
                                                                  → propose
                                                                  → human_review（人工确认）
                                                                       ├─ 同意 → 确认落库 → create_work_order
                                                                       └─ 拒绝 → handover_human
                                                                  → finalize
  每个工具节点后接一个 retry 守卫：工具失败 → retry 节点 → 回到原节点（最多 N 次）→ handle_error
"""

from __future__ import annotations

import uuid
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import db, planner
from .config import AgentParams
from .tools import Toolbox, evidence_text

try:  # LangGraph >= 0.2.57 的人机协同中断原语
    from langgraph.types import Command, interrupt  # noqa: F401

    HAS_INTERRUPT = True
except Exception:  # pragma: no cover - 兼容旧版本
    HAS_INTERRUPT = False


class AgentState(TypedDict, total=False):
    question: str
    intent: str
    planner: str
    lot_id: str
    scan: dict
    sensor: dict
    risk: dict
    explanation: dict
    component_mapping: dict
    pattern: dict
    evidence: dict
    decision: dict
    proposal: dict
    approval: dict
    work_order: dict
    report: str
    llm_used: bool
    stage: str
    last_error: str
    failed_node: str
    retry_target: str
    retry_counts: dict
    trace: list
    run_id: str
    finished: bool


TOOL_NODES = [
    "fetch_sensor",
    "predict_failure",
    "explain_failure",
    "lookup_component_mapping",
    "retrieve_manual",
    "simulate_decision",
    "create_work_order",
]


def build_graph(toolbox: Toolbox, params: AgentParams | None = None):
    """构建并编译 LangGraph。传入 Toolbox 后返回可调用的 compiled graph。"""

    params = params or toolbox.params
    max_retries = params.max_retries

    # ------------------------------------------------------------ 节点实现
    def parse_intent_node(state: AgentState) -> dict:
        parsed = planner.parse_intent(state["question"], toolbox.lots)
        db.start_agent_run(
            toolbox.run_id,
            question=state["question"],
            intent=parsed["intent"],
            path=toolbox.db_path,
        )
        return {
            "intent": parsed["intent"],
            "lot_id": parsed["lot_id"],
            "planner": parsed["planner"],
            "stage": "意图解析",
            "retry_counts": {},
            "last_error": "",
            "trace": list(toolbox.trace),
            "run_id": toolbox.run_id,
        }

    def scan_stream_node(state: AgentState) -> dict:
        result = toolbox.scan_recent(window=300)
        if result.get("n_high_risk"):
            result["suggested_lot"] = result["high_risk_lots"][0]["lot_id"]
        return {
            "scan": result,
            "lot_id": result.get("suggested_lot", state.get("lot_id", "")),
            "stage": "批次巡检",
            "trace": list(toolbox.trace),
        }

    def fetch_sensor_node(state: AgentState) -> dict:
        try:
            data = toolbox.get_sensor_data(state["lot_id"])
            return {"sensor": data, "last_error": "", "stage": "读取工艺信号",
                    "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "fetch_sensor",
                    "trace": list(toolbox.trace)}

    def predict_node(state: AgentState) -> dict:
        try:
            data = toolbox.predict_failure(state["lot_id"])
            return {"risk": data, "last_error": "", "stage": "风险预测",
                    "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "predict_failure",
                    "trace": list(toolbox.trace)}

    def explain_node(state: AgentState) -> dict:
        try:
            data = toolbox.explain_failure(state["lot_id"])
            return {"explanation": data, "last_error": "", "stage": "异常归因",
                    "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "explain_failure",
                    "trace": list(toolbox.trace)}

    def lookup_mapping_node(state: AgentState) -> dict:
        try:
            data = toolbox.lookup_component_mapping(
                state["lot_id"], state.get("explanation") or {}
            )
            return {
                "component_mapping": data["mapping"],
                "pattern": data["pattern"],
                "last_error": "",
                "stage": "部件映射与模式匹配",
                "trace": list(toolbox.trace),
            }
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "lookup_component_mapping",
                    "trace": list(toolbox.trace)}

    def retrieve_node(state: AgentState) -> dict:
        try:
            expl = state.get("explanation") or {}
            stations = [s["station"] for s in expl.get("station_ranking", [])][:2] or ["工序站"]
            high_risk = bool((state.get("risk") or {}).get("is_high"))
            pattern = state.get("pattern") or {}
            mapping = state.get("component_mapping") or {}
            groups = mapping.get("parameter_groups") or []
            parameter_group = (
                pattern.get("parameter_group")
                or (groups[0]["parameter_group"] if groups else "未分组参数")
            )
            joint_query = toolbox.patterns.joint_query(
                pattern or {"station": stations[0]}, parameter_group
            )
            queries = [joint_query] + toolbox.kb.aspect_queries(stations[:1], high_risk=high_risk)
            data = toolbox.search_maintenance_manual(queries)
            return {"evidence": data, "last_error": "", "stage": "联合模式检索维修依据",
                    "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "retrieve_manual",
                    "trace": list(toolbox.trace)}

    def simulate_node(state: AgentState) -> dict:
        try:
            risk = (state.get("risk") or {}).get("risk")
            pattern = state.get("pattern") or {}
            data = toolbox.simulate_maintenance_decision(
                state["lot_id"],
                risk=risk,
                pattern=pattern,
                estimated_hours=float(pattern.get("estimated_hours", toolbox.business.repair_hours)),
            )
            return {"decision": data, "last_error": "", "stage": "模拟维保决策",
                    "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "simulate_decision",
                    "trace": list(toolbox.trace)}

    def propose_node(state: AgentState) -> dict:
        risk = state.get("risk") or {}
        decision = state.get("decision") or {}
        expl = state.get("explanation") or {}
        mapping = state.get("component_mapping") or {}
        pattern = state.get("pattern") or {}
        ev = (state.get("evidence") or {}).get("evidence", [])
        stations = [s["station"] for s in expl.get("station_ranking", [])]
        station = expl.get("suspected_station") or (stations[0] if stations else "工序站A")
        best_id = decision.get("recommended", "A")
        best = next((o for o in decision.get("options", []) if o["id"] == best_id), None)
        best_name = best["name"] if best else ""
        possible_components = mapping.get("possible_components") or []
        component_names = [c["component"] for c in possible_components]
        checklist = mapping.get("checklist") or []
        component_text = "、".join(component_names[:2]) or "相关传感器与执行部件"
        check_text = "；".join(checklist[:2]) or "执行零点校验、接线检查与部件点检"

        if best_id == "A":
            action = f"立即停机检修：优先核查{component_text}；{check_text}"
        elif best_id == "B":
            action = f"{best_name}：期间加严抽检，并准备{component_text}的备件与工具"
        else:
            action = f"维持生产并加严抽检；若{station}风险继续上升，立即围绕{component_text}停机核查"

        p = float(risk.get("risk", 0.0))
        thr = float(risk.get("threshold", 0.5))
        severity = pattern.get("severity") or "中"
        priority = "高" if severity == "高" and p >= thr else ("中" if p >= thr else "低")

        spare_candidates = {
            "密封件": ["密封", "泄漏", "O 型圈", "门封"],
            "质量流量控制器(MFC)": ["MFC", "流量"],
            "射频匹配网络部件": ["射频", "匹配", "反射功率"],
            "静电吸盘(ESC)": ["静电吸盘", "ESC"],
            "温度传感器/热电偶": ["温度传感器", "热电偶", "零点校验"],
        }
        ev_text = " ".join(e["text"] for e in ev)
        spares = [name for name, kws in spare_candidates.items() if any(k in ev_text for k in kws)]

        proposal = {
            "lot_id": state["lot_id"],
            "simulation_mode": True,
            "simulation_notice": "以下为半导体工序异常诊断与维保决策的演示模拟方案，不连接真实机台。",
            "station": station,
            "priority": priority,
            "action": action,
            "owner": f"{station}维护组",
            "machine_id": f"待绑定机台（{station}）",
            "spare_parts": "、".join(spares),
            "repair_hours": float(pattern.get("estimated_hours", toolbox.business.repair_hours)),
            "risk": round(p, 4),
            "evidence_summary": evidence_text(ev, k=2) or "预测模型输出",
            "options": decision.get("options", []),
            "mapping_status": mapping.get("status_label", "演示映射（待核验）"),
            "possible_components": component_names[:6],
            "checklist": checklist[:10],
            "pattern_id": pattern.get("pattern_id", ""),
            "pattern_name": pattern.get("pattern_name", ""),
            "severity": severity,
            "approval_request_code": f"AP-{uuid.uuid4().hex[:10]}",
        }
        return {"proposal": proposal, "last_error": "", "stage": "形成建议",
                "trace": list(toolbox.trace)}

    def low_risk_node(state: AgentState) -> dict:
        risk = state.get("risk") or {}
        proposal = {
            "lot_id": state["lot_id"],
            "station": "-",
            "priority": "低",
            "action": "维持正常生产，纳入趋势观察，下一班次复核",
            "owner": "-",
            "spare_parts": "",
            "repair_hours": 0.0,
            "risk": round(float(risk.get("risk", 0.0)), 4),
            "evidence_summary": "风险概率低于阈值，未触发工单",
            "options": [],
        }
        return {"proposal": proposal, "stage": "低风险放行", "trace": list(toolbox.trace)}

    def review_node(state: AgentState) -> dict:
        if state.get("approval"):
            return {}
        prop = state.get("proposal") or {}
        request_code = prop.get("approval_request_code") or f"AP-{uuid.uuid4().hex[:10]}"
        request = db.ensure_approval_request(
            request_code=request_code,
            lot_id=state.get("lot_id", ""),
            proposal=prop,
            path=toolbox.db_path,
        )
        payload = {
            "type": "approval_request",
            "request_code": request_code,
            "request_status": request["status"],
            "lot_id": state.get("lot_id"),
            "proposal": prop,
            "decision": state.get("decision"),
        }
        if HAS_INTERRUPT:
            db.update_agent_run(
                toolbox.run_id,
                status="waiting_confirmation",
                stage="等待人工确认",
                path=toolbox.db_path,
            )
            decision = interrupt(payload)
            if not isinstance(decision, dict):
                decision = {"approved": bool(decision)}
            decision.setdefault("operator", "值班工程师")
            decided = db.decide_approval_request(
                request_code,
                approved=bool(decision.get("approved")),
                operator=str(decision.get("operator", "值班工程师")),
                note=str(decision.get("note", "")),
                path=toolbox.db_path,
            )
            decision.update(
                {
                    "request_code": request_code,
                    "status": decided["status"],
                    "decided_at": decided["decided_at"],
                }
            )
            return {"approval": decision}
        return {"approval": {"approved": None, "operator": "待确认"}}

    def create_work_order_node(state: AgentState) -> dict:
        prop = state.get("proposal") or {}
        risk = state.get("risk") or {}
        try:
            data = toolbox.create_work_order(
                lot_id=state["lot_id"],
                station=prop.get("station", "-"),
                priority=prop.get("priority", "中"),
                action=prop.get("action", ""),
                approval_code=(state.get("approval") or {}).get("request_code"),
                machine_id=prop.get("machine_id", "未绑定机台"),
                pattern_id=prop.get("pattern_id", ""),
                pattern_name=prop.get("pattern_name", ""),
                severity=prop.get("severity", ""),
                checklist=prop.get("checklist", []),
                disposition_plan=(state.get("pattern") or {}).get("disposition_plan", []),
                owner=prop.get("owner", "设备维护组"),
                spare_parts=prop.get("spare_parts", ""),
                risk=risk.get("risk", 0.0),
                evidence=prop.get("evidence_summary", ""),
                repair_hours=float(prop.get("repair_hours") or toolbox.business.repair_hours),
            )
            return {"work_order": data["work_order"], "last_error": "",
                    "stage": "生成工单", "trace": list(toolbox.trace)}
        except Exception as exc:  # noqa: BLE001
            return {"last_error": str(exc), "failed_node": "create_work_order",
                    "trace": list(toolbox.trace)}

    def handover_node(state: AgentState) -> dict:
        return {
            "stage": "人工接管",
            "proposal": {**(state.get("proposal") or {}),
                         "action": "工程师拒绝自动派工，转人工处理并记录原因"},
            "trace": list(toolbox.trace),
        }

    def retry_node(state: AgentState) -> dict:
        target = state.get("failed_node") or "fetch_sensor"
        counts = dict(state.get("retry_counts") or {})
        counts[target] = counts.get(target, 0) + 1
        return {
            "retry_target": target,
            "retry_counts": counts,
            "last_error": "",
            "stage": f"重试 {target}（第 {counts[target]} 次）",
            "trace": list(toolbox.trace),
        }

    def handle_error_node(state: AgentState) -> dict:
        db.update_agent_run(
            toolbox.run_id,
            status="failed",
            stage="异常终止",
            final_report=str(state.get("last_error") or "工具连续失败"),
            path=toolbox.db_path,
        )
        return {
            "stage": "异常终止",
            "report": (
                "工具连续失败，已停止自动执行并转人工处理。"
                f"最后一次错误：{state.get('last_error')}"
            ),
            "finished": True,
            "trace": list(toolbox.trace),
        }

    def finalize_node(state: AgentState) -> dict:
        report, used_llm = planner.compose_report(state)
        approval = state.get("approval") or {}
        stage = "完成（人工接管）" if approval.get("approved") is False else "完成"
        db.update_agent_run(
            toolbox.run_id,
            status="completed",
            stage=stage,
            final_report=report,
            path=toolbox.db_path,
        )
        return {"report": report, "llm_used": used_llm, "stage": stage, "finished": True,
                "trace": list(toolbox.trace)}

    # -------------------------------------------------------------- 路由函数
    def guard(node: str, ok_target: str):
        def route(state: AgentState) -> str:
            if not state.get("last_error"):
                return ok_target
            counts = state.get("retry_counts") or {}
            if counts.get(node, 0) < max_retries:
                return "retry"
            return "handle_error"

        return route

    def route_after_intent(state: AgentState) -> str:
        return "scan_stream" if state.get("intent") == "scan" else "fetch_sensor"

    def route_by_risk(state: AgentState) -> str:
        risk = state.get("risk") or {}
        return "explain_failure" if risk.get("is_high") else "low_risk_report"

    def route_retry(state: AgentState) -> str:
        return state.get("retry_target", "fetch_sensor")

    def route_approval(state: AgentState) -> str:
        approval = state.get("approval") or {}
        return "create_work_order" if approval.get("approved") else "handover_human"

    # ------------------------------------------------------------ 构图
    g = StateGraph(AgentState)
    g.add_node("parse_intent", parse_intent_node)
    g.add_node("scan_stream", scan_stream_node)
    g.add_node("route_risk", lambda state: {})
    g.add_node("fetch_sensor", fetch_sensor_node)
    g.add_node("predict_failure", predict_node)
    g.add_node("explain_failure", explain_node)
    g.add_node("lookup_component_mapping", lookup_mapping_node)
    g.add_node("retrieve_manual", retrieve_node)
    g.add_node("simulate_decision", simulate_node)
    g.add_node("propose", propose_node)
    g.add_node("low_risk_report", low_risk_node)
    g.add_node("human_review", review_node)
    g.add_node("create_work_order", create_work_order_node)
    g.add_node("handover_human", handover_node)
    g.add_node("retry", retry_node)
    g.add_node("handle_error", handle_error_node)
    g.add_node("finalize", finalize_node)

    g.add_edge(START, "parse_intent")
    g.add_conditional_edges(
        "parse_intent",
        route_after_intent,
        {"scan_stream": "scan_stream", "fetch_sensor": "fetch_sensor"},
    )
    g.add_edge("scan_stream", "finalize")

    for node, ok_target in [
        ("fetch_sensor", "predict_failure"),
        ("predict_failure", "route_risk"),
        ("explain_failure", "lookup_component_mapping"),
        ("lookup_component_mapping", "retrieve_manual"),
        ("retrieve_manual", "simulate_decision"),
        ("simulate_decision", "propose"),
        ("create_work_order", "finalize"),
    ]:
        mapping = {"retry": "retry", "handle_error": "handle_error", ok_target: ok_target}
        g.add_conditional_edges(node, guard(node, ok_target), mapping)

    g.add_conditional_edges(
        "route_risk",
        route_by_risk,
        {"explain_failure": "explain_failure", "low_risk_report": "low_risk_report"},
    )
    g.add_edge("low_risk_report", "finalize")
    g.add_edge("propose", "human_review")
    g.add_conditional_edges(
        "human_review",
        route_approval,
        {"create_work_order": "create_work_order", "handover_human": "handover_human"},
    )
    g.add_edge("handover_human", "finalize")
    g.add_conditional_edges("retry", route_retry, {n: n for n in TOOL_NODES})
    g.add_edge("handle_error", END)
    g.add_edge("finalize", END)

    return g.compile(checkpointer=MemorySaver())


def new_thread(toolbox: Toolbox) -> dict:
    toolbox.reset_trace()
    return {"configurable": {"thread_id": f"zhiwei-{uuid.uuid4().hex[:8]}"}}


def invoke(toolbox: Toolbox, graph, question: str, config: dict | None = None) -> dict:
    config = config or new_thread(toolbox)
    return graph.invoke({"question": question, "trace": []}, config)


def resume(graph, config: dict, payload: dict) -> dict:
    """人工确认后继续执行（LangGraph 中断恢复）。"""

    if not HAS_INTERRUPT:
        raise RuntimeError("当前 langgraph 版本不支持 interrupt，请升级到 0.2.57 以上")
    return graph.invoke(Command(resume=payload), config)


def snapshot(graph, config: dict) -> dict:
    state = graph.get_state(config)
    values = dict(state.values) if state and state.values else {}
    return {"values": values, "next": list(state.next) if state else []}

"""智维Agent 自检脚本 —— 一条命令跑完全部验收检查。

用法：
    python selftest.py            # 跑全部检查
    python selftest.py -v         # 显示每一步的详细内容

覆盖范围：
    数据完整性 → 预处理 → 模型产物 → 知识库 → 映射/模式/工具 → 工作流 → 审计指标

自检使用独立的临时工单库，不会污染 artifacts/workorders.db。
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import traceback
from pathlib import Path

RESULTS: list[tuple[str, bool, str]] = []
VERBOSE = False


def check(name: str):
    """执行检查并把结果登记进结果表（装饰时立即运行）。"""

    def deco(fn):
        try:
            detail = fn() or ""
            RESULTS.append((name, True, str(detail)))
            print(f"  ✅ {name}")
            if VERBOSE and detail:
                print(f"       {detail}")
        except Exception as exc:  # noqa: BLE001
            RESULTS.append((name, False, str(exc)))
            print(f"  ❌ {name}  →  {exc}")
            if VERBOSE:
                traceback.print_exc()
        return fn

    return deco


def section(title: str) -> None:
    print(f"\n{'─' * 66}\n{title}\n{'─' * 66}")


def main() -> int:
    global VERBOSE
    ap = argparse.ArgumentParser()
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()
    VERBOSE = args.verbose

    # 延迟导入，让 --help 也能快速返回
    from zhiwei import db
    from zhiwei.config import METRICS_PATH, MODEL_PATH, PREPROCESS_PATH
    from zhiwei.data import load_secom
    from zhiwei.graph import build_graph, invoke, new_thread, resume, snapshot
    from zhiwei.model import load_lots, load_metrics
    from zhiwei.tools import Toolbox

    tmp_db = Path(tempfile.mkdtemp(prefix="zhiwei_selftest_")) / "workorders.db"

    # ------------------------------------------------------------ 数据
    section("① 数据集完整性")

    @check("SECOM 原始文件可读取，形状为 1567 × 591")
    def _():
        X, y, ts = load_secom()
        assert X.shape == (1567, 591), f"实际 {X.shape}"
        assert len(y) == 1567 and len(ts) == 1567
        return f"{X.shape[0]} 批次 × {X.shape[1]} 路信号"

    @check("异常批次数量为 104（占比约 6.6%）")
    def _():
        _, y, _ = load_secom()
        assert int(y.sum()) == 104, f"实际 {int(y.sum())}"
        return f"{int(y.sum())} 条异常，占比 {y.mean():.2%}"

    @check("时间戳完整且跨度合理")
    def _():
        _, _, ts = load_secom()
        assert ts.isna().sum() == 0
        return f"{ts.min():%Y-%m-%d} → {ts.max():%Y-%m-%d}"

    # ------------------------------------------------------------ 模型
    section("② 模型与预处理产物")

    @check("模型 / 预处理 / 指标文件齐备")
    def _():
        for p in (MODEL_PATH, PREPROCESS_PATH, METRICS_PATH):
            assert p.exists(), f"缺少 {p.name}"
        return "risk_model.joblib / preprocess.joblib / metrics.json"

    @check("主指标达到合格线（PR-AUC > 0.10 且高于基准不良率）")
    def _():
        m = load_metrics()
        assert m, "metrics.json 为空"
        pr, base = m["cv"]["pr_auc"], m["base_rate"]
        assert pr > 0.10, f"PR-AUC 仅 {pr}"
        assert pr > base, "PR-AUC 未超过基准不良率"
        return f"PR-AUC {pr} / 基准 {base} = {pr / base:.1f} 倍"

    @check("上线模型为集成模型（≥2 个基学习器）")
    def _():
        from zhiwei.model import RiskModel

        model = RiskModel.load()
        assert len(model.estimators) >= 2, f"只有 {len(model.estimators)} 个"
        return f"{model.kind} × {len(model.estimators)}，触发阈值 {model.threshold:.1%}"

    @check("批次评分表完整、概率合法、编号唯一")
    def _():
        lots = load_lots()
        assert len(lots) == 1567
        assert lots["lot_id"].is_unique
        assert lots["risk"].between(0, 1).all()
        return f"{len(lots)} 条，风险区间 {lots['risk'].min():.4f} ~ {lots['risk'].max():.4f}"

    @check("风险分层有效：高档次异常率显著高于基准")
    def _():
        lots = load_lots()
        high = lots.loc[lots["level"] == "高", "y_true"].mean()
        base = lots["y_true"].mean()
        assert high > base * 1.5, f"高档次 {high:.3f} vs 基准 {base:.3f}"
        return f"高档次 {high:.1%} vs 基准 {base:.1%}"

    # ------------------------------------------------------------ 知识库
    section("③ 维修知识库（RAG）")

    toolbox = Toolbox.build()
    toolbox.db_path = tmp_db
    toolbox.reset_trace()

    @check("知识库加载成功且条目充足")
    def _():
        assert len(toolbox.kb.docs) >= 20, f"仅 {len(toolbox.kb.docs)} 条"
        return f"{len(toolbox.kb.docs)} 条知识片段，后端 {toolbox.kb.backend}"

    @check("检索能命中相关 SOP 并给出出处")
    def _():
        hits = toolbox.kb.search("过程参数漂移 排查 停机", k=3)
        assert hits, "没有命中任何条目"
        assert all(h.citation for h in hits)
        return "命中：" + "、".join(h.citation for h in hits[:2])

    # ------------------------------------------------------------ 工具
    section("④ 映射层、模式库与工具逐个调用")

    high_lot = str(toolbox.lots.nlargest(1, "risk")["lot_id"].iloc[0])
    low_lot = str(
        toolbox.lots[toolbox.lots["risk"] < toolbox.model.threshold * 0.5]
        .sort_values("timestamp").iloc[-1]["lot_id"]
    )

    @check(f"get_sensor_data 能读出信号与偏差（{high_lot}）")
    def _():
        d = toolbox.get_sensor_data(high_lot)
        assert d["n_signals"] > 0 and d["signals"]
        top = d["signals"][0]
        return f"{d['n_signals']} 路信号，最大偏差信号 {top['feature']}（{top['z']}σ）"

    @check(f"predict_failure 返回合法概率与等级（{high_lot}）")
    def _():
        d = toolbox.predict_failure(high_lot)
        assert 0 <= d["risk"] <= 1
        assert d["level"] in {"高", "中", "低"}
        return f"风险 {d['risk']:.1%}，等级 {d['level']}，来源 {d['risk_source']}"

    @check(f"explain_failure 给出带贡献值的归因（{high_lot}）")
    def _():
        d = toolbox.explain_failure(high_lot)
        assert d["contributions"], "没有归因结果"
        assert d["suspected_station"].startswith("工序站")
        return f"后端 {d['backend']}，定位 {d['suspected_station']}"

    @check("Top-30 参数部件映射表可审阅且显式标注演示状态")
    def _():
        mapping = toolbox.mapper.data
        assert mapping["top_n"] == 30
        assert len(mapping["feature_index"]) == 30
        assert mapping["verified"] is False
        assert mapping["mapping_status"] == "demonstration"
        assert all(g["possible_components"] and g["sop_citations"] for g in mapping["groups"])
        return f"{len(mapping['groups'])} 个参数组 / {len(mapping['feature_index'])} 路 Top-30 信号"

    @check("映射查表能把 SHAP 信号转为可能部件、核查清单与 SOP")
    def _():
        explanation = toolbox.explain_failure(high_lot)
        d = toolbox.lookup_component_mapping(high_lot, explanation)
        m = d["mapping"]
        assert m["possible_components"] and m["checklist"] and m["sop_citations"]
        assert d["pattern"]["pattern_id"]
        assert "工序站" in d["rag_query"] and d["pattern"]["pattern_name"] in d["rag_query"]
        return f"{len(m['possible_components'])} 个候选部件；模式 {d['pattern']['pattern_name']}"

    @check("异常模式库字段完整，RAG 使用站+参数组+模式联合查询")
    def _():
        p = toolbox.patterns.patterns[0]
        required = {
            "severity", "possible_components", "checklist",
            "disposition_plan", "estimated_hours", "rag_terms",
        }
        assert required <= set(p)
        q = toolbox.patterns.joint_query(p, "温度与热场参数组")
        assert p["station"] in q and "温度与热场参数组" in q and p["pattern_name"] in q
        return f"{len(toolbox.patterns.patterns)} 个模式，字段完整"

    @check("search_maintenance_manual 返回带出处的依据")
    def _():
        d = toolbox.search_maintenance_manual("工序站A 过程参数漂移 点检")
        assert d["evidence"] and d["evidence"][0]["citation"]
        return f"命中 {len(d['evidence'])} 条，首条 {d['evidence'][0]['citation']}"

    @check("simulate_maintenance_decision 给出 A/B/C 三方案并排序")
    def _():
        d = toolbox.simulate_maintenance_decision(high_lot)
        assert len(d["options"]) == 3
        costs = [o["expected_cost"] for o in d["options"]]
        assert costs == sorted(costs), "方案未按代价排序"
        assert d["recommended"] in {"A", "B", "C"}
        assert d["engine"] == "deterministic-python-v2"
        assert "severity_score" in d["inputs"] and "order_urgency" in d["inputs"]
        return f"推荐方案 {d['recommended']}，期望代价 ¥{costs[0]:,.0f}"

    @check("决策引擎确定性：相同输入完全复现，紧急度参与成本计算")
    def _():
        from zhiwei.decision import DecisionInputs, evaluate_decisions

        normal = DecisionInputs(
            risk=0.8, severity_score=0.9, order_urgency=0.2,
            downtime_cost_per_hour=3000, estimated_hours=1.5, horizon_hours=8,
        )
        urgent = DecisionInputs(
            risk=0.8, severity_score=0.9, order_urgency=0.95,
            downtime_cost_per_hour=3000, estimated_hours=1.5, horizon_hours=8,
        )
        a1 = evaluate_decisions(normal)
        a2 = evaluate_decisions(normal)
        b = evaluate_decisions(urgent)
        assert a1 == a2
        assert a1["inputs"]["order_urgency"] != b["inputs"]["order_urgency"]
        cost_a = {o["id"]: o["expected_cost"] for o in a1["options"]}
        cost_b = {o["id"]: o["expected_cost"] for o in b["options"]}
        assert cost_a["A"] != cost_b["A"], "订单紧急度没有进入确定性成本"
        return f"紧急度 0.2→0.95：立即检修成本 ¥{cost_a['A']:,.0f}→¥{cost_b['A']:,.0f}"

    @check("工单创建受人工确认状态机保护")
    def _():
        blocked = False
        try:
            toolbox.create_work_order(
                lot_id=high_lot, station="工序站A", priority="高",
                action="未审批写入测试", risk=0.9,
            )
        except PermissionError:
            blocked = True
        assert blocked, "未审批工单没有被阻止"
        request = db.ensure_approval_request(
            request_code="AP-SELFTEST-001",
            lot_id=high_lot,
            proposal={"action": "自检"},
            path=tmp_db,
        )
        assert request["status"] == "等待确认"
        db.decide_approval_request(
            "AP-SELFTEST-001", approved=True, operator="自检", path=tmp_db
        )
        d = toolbox.create_work_order(
            lot_id=high_lot, station="工序站A", priority="高",
            action="自检写入：立即停机检修", risk=0.9,
            approval_code="AP-SELFTEST-001", machine_id="DEMO-EQ-01",
            pattern_id="A-multi_signal", pattern_name="多参数联动异常", severity="高",
            checklist=["核对传感器", "检查接线"],
            disposition_plan=["隔离批次", "检修", "复测"],
        )
        code = d["work_order"]["code"]
        df = db.list_work_orders(tmp_db)
        assert code in set(df["code"]), "工单未落库"
        assert d["work_order"]["machine_id"] == "DEMO-EQ-01"
        assert d["work_order"]["pattern_name"] == "多参数联动异常"
        return f"未确认被拒绝；确认后 {code} 落库，含机台/模式/清单"

    @check("verify_after_action 完成前后风险对比并写入复盘")
    def _():
        code = db.list_work_orders(tmp_db)["code"].iloc[0]
        d = toolbox.verify_after_action(code, after_risk=0.05, note="自检复测")
        wo = d["work_order"]
        assert wo["status"] == "已完成" and wo["verification_status"] == "模拟复测通过"
        assert wo["risk_reduction"] > 0
        assert wo["simulation_mode"] == 1 and "演示模拟" in wo["review_report"]
        assert "处置前风险" in d["review_report"]
        return f"{code}：90% → 5%，{wo['verification_status']}"

    # ------------------------------------------------------------ 图
    section("⑤ LangGraph 四条执行分支")
    graph = build_graph(toolbox)

    @check("高风险链路：走到人工确认并暂停")
    def _():
        before = len(db.list_work_orders(tmp_db))
        cfg = new_thread(toolbox)
        state = invoke(toolbox, graph, f"批次 {high_lot} 为什么风险高？要不要停机检修？", cfg)
        snap = snapshot(graph, cfg)
        assert "human_review" in snap["next"], f"next={snap['next']}"
        assert state.get("risk") and state.get("decision") and state.get("proposal")
        assert state.get("component_mapping") and state.get("pattern")
        assert len(db.list_work_orders(tmp_db)) == before, "等待确认时不应提前写工单"
        request_code = state["proposal"]["approval_request_code"]
        assert db.get_approval_request(request_code, tmp_db)["status"] == "等待确认"
        return f"{high_lot} 已出方案并等待确认，未写工单，轨迹 {len(state['trace'])} 步"

    @check("人工确认拒绝：不生成工单，转人工处理")
    def _():
        before = len(db.list_work_orders(tmp_db))
        cfg = new_thread(toolbox)
        invoke(toolbox, graph, f"批次 {high_lot} 要不要停机检修？", cfg)
        state = resume(graph, cfg, {"approved": False, "operator": "自检"})
        after = len(db.list_work_orders(tmp_db))
        assert after == before, "拒绝后仍然生成了工单"
        assert (state.get("approval") or {}).get("approved") is False, "审批结果未记录"
        assert state.get("stage") == "完成（人工接管）", f"阶段为 {state.get('stage')}"
        return f"工单数保持 {after} 条，阶段 {state.get('stage')}"

    @check("人工确认通过后才生成含异常模式的工程化工单")
    def _():
        before = len(db.list_work_orders(tmp_db))
        cfg = new_thread(toolbox)
        invoke(toolbox, graph, f"批次 {high_lot} 为什么风险高？要不要停机检修？", cfg)
        state = resume(graph, cfg, {"approved": True, "operator": "自检"})
        wo = state.get("work_order") or {}
        assert wo.get("code"), "确认后没有生成工单"
        assert wo.get("approval_code") and wo.get("pattern_id") and wo.get("checklist")
        assert wo.get("simulation_mode") == 1 and "演示模拟" in wo.get("simulation_notice", "")
        assert len(db.list_work_orders(tmp_db)) == before + 1
        return f"{wo['code']}：确认人 {state['approval']['operator']}，模式 {wo['pattern_name']}"

    @check("低风险链路：不触发决策与工单")
    def _():
        before = len(db.list_work_orders(tmp_db))
        cfg = new_thread(toolbox)
        state = invoke(toolbox, graph, f"批次 {low_lot} 需要检修吗？", cfg)
        after = len(db.list_work_orders(tmp_db))
        assert after == before, "低风险却生成了工单"
        assert state.get("stage") == "完成"
        assert state.get("decision") in (None, {}), "低风险不应进入决策模拟"
        return f"{low_lot} 风险 {(state.get('risk') or {}).get('risk', 0):.1%} → 放行"

    @check("工具失败后可自动重试并恢复")
    def _():
        os.environ["ZHIWEI_DEMO_FAIL_FIRST_CALL"] = "search_maintenance_manual"
        try:
            cfg = new_thread(toolbox)
            state = invoke(toolbox, graph, f"批次 {high_lot} 为什么风险高？", cfg)
        finally:
            os.environ.pop("ZHIWEI_DEMO_FAIL_FIRST_CALL", None)
        trace = state["trace"]
        failed = [i for i, s in enumerate(trace) if not s["ok"]]
        assert failed, "没有出现失败记录"
        assert any(s["ok"] for s in trace[failed[0]:]), "失败之后没有恢复"
        return f"第 {failed[0] + 1} 步失败，随后成功恢复，共 {len(trace)} 步"

    @check("巡检分支：扫描批次流并给出优先排查对象")
    def _():
        cfg = new_thread(toolbox)
        state = invoke(toolbox, graph, "帮我扫描最近的批次，看看有没有异常", cfg)
        scan = state.get("scan") or {}
        assert scan.get("n_lots"), "没有巡检结果"
        return f"扫描 {scan['n_lots']} 批，高风险 {scan['n_high_risk']} 个，建议排查 {scan.get('suggested_lot')}"

    @check("工具调用已落入 SQLite 审计库且任务完成可统计")
    def _():
        calls = db.list_tool_calls(tmp_db, limit=1000)
        runs = db.list_agent_runs(tmp_db, limit=1000)
        assert len(calls) > 10, f"审计日志仅 {len(calls)} 条"
        assert {"run_id", "created_at", "tool", "args_json", "output_json", "elapsed_ms"} <= set(calls.columns)
        assert (runs["status"] == "completed").any()
        assert (runs["status"] == "waiting_confirmation").any()
        return f"{len(calls)} 次工具调用 / {len(runs)} 次 Agent 运行"

    @check("指标脚本口径可计算工具成功率、完成率与 RAG 引用命中率")
    def _():
        from zhiwei.evaluation import evaluate_audit, evaluate_rag

        audit = evaluate_audit(tmp_db)
        rag = evaluate_rag(toolbox.kb)
        assert audit["tool_call_success_rate"] is not None
        assert audit["task_completion_rate"] is not None
        assert rag["citation_hit_rate"] is not None
        return (
            f"工具成功率 {audit['tool_call_success_rate']:.1%}，"
            f"完成率 {audit['task_completion_rate']:.1%}，"
            f"RAG 命中率 {rag['citation_hit_rate']:.1%}"
        )

    # ------------------------------------------------------------ 汇总
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    failed = len(RESULTS) - passed
    section("自检汇总")
    print(f"  通过 {passed} / {len(RESULTS)} 项" + (f"，失败 {failed} 项" if failed else "，全部通过 🎉"))
    if failed:
        print("\n  未通过项：")
        for name, ok, detail in RESULTS:
            if not ok:
                print(f"    ❌ {name}：{detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

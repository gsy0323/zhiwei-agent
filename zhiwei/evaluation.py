"""可验证指标：模型分类、Agent 工具执行与 RAG 引用正确率。"""

from __future__ import annotations

from pathlib import Path

from . import db


RAG_EVAL_CASES = [
    {
        "query": "设备维护 响应分级 异常 处置闭环",
        "expected_citation": "01_设备维护总则与响应分级 · 3. 响应分级",
    },
    {
        "query": "刻蚀 薄膜设备 计划点检项目 每班次",
        "expected_citation": "02_刻蚀与薄膜工序设备点检SOP · 2. 计划点检项目（每班次）",
    },
    {
        "query": "过程参数漂移 排查顺序 由外到内",
        "expected_citation": "03_过程参数漂移排查指南 · 3. 排查顺序（由外到内）",
    },
    {
        "query": "设备停机检修 安全要求 上锁挂牌",
        "expected_citation": "04_设备停机与安全规范 · 3. 安全要求",
    },
    {
        "query": "良率异常批次 在制品处置 追溯",
        "expected_citation": "05_良率异常批次处置与追溯 · 2. 在制品处置",
    },
    {
        "query": "备件与工单 优先级 响应时限",
        "expected_citation": "06_备件与工单管理规范 · 3. 优先级与响应时限",
    },
]


def evaluate_rag(kb, cases: list[dict] | None = None, k: int = 3) -> dict:
    cases = cases or RAG_EVAL_CASES
    details = []
    hits = 0
    for case in cases:
        found = kb.search(case["query"], k=k)
        citations = [hit.citation for hit in found]
        matched = case["expected_citation"] in citations
        hits += int(matched)
        details.append(
            {
                **case,
                "retrieved_citations": citations,
                "matched": matched,
                "rank": citations.index(case["expected_citation"]) + 1 if matched else None,
            }
        )
    return {
        "metric": "标注查询集的引用命中率",
        "k": k,
        "n_cases": len(cases),
        "citation_hit_rate": round(hits / len(cases), 4) if cases else None,
        "top1_accuracy": round(
            sum(1 for item in details if item["rank"] == 1) / len(cases), 4
        ) if cases else None,
        "details": details,
    }


def evaluate_audit(db_path: Path | str = db.DB_PATH) -> dict:
    calls = db.list_tool_calls(db_path, limit=100_000)
    runs = db.list_agent_runs(db_path, limit=100_000)
    total_calls = int(len(calls))
    success_rate = round(float(calls["ok"].mean()), 4) if total_calls else None
    retry_rate = (
        round(float((calls["attempt"] > 1).mean()), 4) if total_calls else None
    )
    total_runs = int(len(runs))
    completion_rate = (
        round(float((runs["status"] == "completed").mean()), 4) if total_runs else None
    )
    by_tool = []
    if total_calls:
        for tool, group in calls.groupby("tool"):
            by_tool.append(
                {
                    "tool": tool,
                    "calls": int(len(group)),
                    "success_rate": round(float(group["ok"].mean()), 4),
                    "avg_elapsed_ms": round(float(group["elapsed_ms"].mean()), 2),
                }
            )
    return {
        "tool_call_success_rate": success_rate,
        "retry_rate": retry_rate,
        "task_completion_rate": completion_rate,
        "n_tool_calls": total_calls,
        "n_agent_runs": total_runs,
        "runs_by_status": (
            runs["status"].value_counts().to_dict() if total_runs else {}
        ),
        "by_tool": by_tool,
    }

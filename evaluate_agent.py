"""生成模型、工具执行与 RAG 的可验证指标。

用法：
    python evaluate_agent.py
    python evaluate_agent.py --db-path artifacts/workorders.db
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from zhiwei.config import AGENT_METRICS_PATH, DB_PATH
from zhiwei.evaluation import evaluate_audit, evaluate_rag
from zhiwei.model import load_metrics
from zhiwei.rag import KnowledgeBase


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=str(DB_PATH))
    parser.add_argument("--output", default=str(AGENT_METRICS_PATH))
    args = parser.parse_args()

    model_metrics = load_metrics()
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "classification": {
            "primary_cv": model_metrics.get("cv", {}),
            "time_holdout": model_metrics.get("holdout", {}),
        },
        "agent_execution": evaluate_audit(Path(args.db_path)),
        "rag": evaluate_rag(KnowledgeBase()),
        "notes": {
            "classification": "来自 SECOM 批次级异常标签，不等同于部件级诊断准确率",
            "rag": "引用正确率使用人工标注的查询—SOP 章节集合计算",
            "task_completion": "来自 agent_runs 中 status=completed 的运行占比",
        },
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

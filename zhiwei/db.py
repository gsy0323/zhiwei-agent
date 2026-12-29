"""SQLite 业务库：审批状态机、维修工单、复测复盘与工具调用审计。"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd

from .config import DB_PATH


SCHEMA = """
CREATE TABLE IF NOT EXISTS work_orders (
    code                TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    lot_id              TEXT NOT NULL,
    station             TEXT NOT NULL,
    priority            TEXT NOT NULL,
    risk                REAL NOT NULL,
    action              TEXT NOT NULL,
    owner               TEXT NOT NULL,
    spare_parts         TEXT,
    due_at              TEXT,
    status              TEXT NOT NULL DEFAULT '待执行',
    evidence            TEXT,
    closed_at           TEXT,
    close_note          TEXT,
    simulation_mode     INTEGER NOT NULL DEFAULT 1,
    simulation_notice   TEXT
);
CREATE TABLE IF NOT EXISTS approval_requests (
    request_code        TEXT PRIMARY KEY,
    created_at          TEXT NOT NULL,
    lot_id              TEXT NOT NULL,
    status              TEXT NOT NULL,
    operator            TEXT,
    decided_at          TEXT,
    decision_note       TEXT,
    proposal_json       TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS tool_call_logs (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id              TEXT NOT NULL,
    created_at          TEXT NOT NULL,
    step_index          INTEGER NOT NULL,
    node                TEXT NOT NULL,
    tool                TEXT NOT NULL,
    tool_doc            TEXT,
    args_json           TEXT NOT NULL,
    output_json         TEXT NOT NULL,
    summary             TEXT,
    elapsed_ms          INTEGER NOT NULL,
    attempt             INTEGER NOT NULL,
    ok                  INTEGER NOT NULL,
    error               TEXT
);
CREATE TABLE IF NOT EXISTS agent_runs (
    run_id              TEXT PRIMARY KEY,
    thread_id           TEXT,
    question            TEXT,
    intent              TEXT,
    status              TEXT NOT NULL,
    stage               TEXT,
    started_at          TEXT NOT NULL,
    finished_at         TEXT,
    final_report        TEXT
);
"""

WORK_ORDER_MIGRATIONS = {
    "machine_id": "TEXT",
    "approval_code": "TEXT",
    "pattern_id": "TEXT",
    "pattern_name": "TEXT",
    "severity": "TEXT",
    "checklist": "TEXT",
    "disposition_plan": "TEXT",
    "before_risk": "REAL",
    "after_risk": "REAL",
    "risk_reduction": "REAL",
    "verification_status": "TEXT DEFAULT '未复测'",
    "verification_source": "TEXT",
    "after_lot_id": "TEXT",
    "verified_at": "TEXT",
    "review_report": "TEXT",
    "simulation_mode": "INTEGER NOT NULL DEFAULT 1",
    "simulation_notice": "TEXT",
}

ALLOWED_TRANSITIONS = {
    "待执行": {"执行中", "已取消"},
    "执行中": {"待复测", "已完成", "已取消"},
    "待复测": {"已完成", "执行中", "已取消"},
}


def connect(path: Path | str = DB_PATH) -> sqlite3.Connection:
    path = Path(path)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(path), check_same_thread=False)
    except (OSError, sqlite3.OperationalError):
        import tempfile

        path = Path(tempfile.gettempdir()) / "zhiwei_workorders.db"
        conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    existing = {row["name"] for row in conn.execute("PRAGMA table_info(work_orders)")}
    for column, ddl in WORK_ORDER_MIGRATIONS.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE work_orders ADD COLUMN {column} {ddl}")
    conn.execute(
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_wo_approval_code "
        "ON work_orders(approval_code) WHERE approval_code IS NOT NULL"
    )
    conn.commit()
    return conn


def _json(value: Any, limit: int = 120_000) -> str:
    text = json.dumps(value, ensure_ascii=False, default=str)
    return text if len(text) <= limit else text[:limit] + "…[truncated]"


def _next_code(conn: sqlite3.Connection, table: str, prefix: str) -> str:
    row = conn.execute(
        f"SELECT code FROM {table} WHERE code LIKE ? ORDER BY code DESC LIMIT 1",
        (prefix + "%",),
    ).fetchone()
    seq = int(row["code"].split("-")[-1]) + 1 if row else 1
    return f"{prefix}{seq:03d}"


# ---------------------------------------------------------------- 人工确认状态机
def ensure_approval_request(
    *,
    request_code: str,
    lot_id: str,
    proposal: dict,
    path: Path | str = DB_PATH,
) -> dict:
    """幂等创建等待确认记录；节点重入不会重复出方案。"""

    now = datetime.now().isoformat(timespec="seconds")
    with closing(connect(path)) as conn:
        conn.execute(
            """INSERT OR IGNORE INTO approval_requests
               (request_code, created_at, lot_id, status, proposal_json)
               VALUES (?,?,?,?,?)""",
            (request_code, now, lot_id, "等待确认", _json(proposal)),
        )
        conn.commit()
        row = conn.execute(
            "SELECT * FROM approval_requests WHERE request_code=?", (request_code,)
        ).fetchone()
        return dict(row)


def decide_approval_request(
    request_code: str,
    *,
    approved: bool,
    operator: str,
    note: str = "",
    path: Path | str = DB_PATH,
) -> dict:
    now = datetime.now().isoformat(timespec="seconds")
    status = "已确认" if approved else "已拒绝"
    with closing(connect(path)) as conn:
        row = conn.execute(
            "SELECT * FROM approval_requests WHERE request_code=?", (request_code,)
        ).fetchone()
        if not row:
            raise ValueError(f"审批单不存在：{request_code}")
        if row["status"] == "等待确认":
            conn.execute(
                """UPDATE approval_requests
                   SET status=?, operator=?, decided_at=?, decision_note=?
                   WHERE request_code=? AND status='等待确认'""",
                (status, operator, now, note, request_code),
            )
            conn.commit()
        elif row["status"] != status:
            raise ValueError(f"审批单已处理：{row['status']}")
        return dict(
            conn.execute(
                "SELECT * FROM approval_requests WHERE request_code=?", (request_code,)
            ).fetchone()
        )


def get_approval_request(request_code: str, path: Path | str = DB_PATH) -> dict | None:
    with closing(connect(path)) as conn:
        row = conn.execute(
            "SELECT * FROM approval_requests WHERE request_code=?", (request_code,)
        ).fetchone()
        return dict(row) if row else None


# ---------------------------------------------------------------- 工单
def _require_confirmed_approval(
    conn: sqlite3.Connection, approval_code: str | None
) -> sqlite3.Row:
    if not approval_code:
        raise PermissionError("禁止绕过人工确认：创建工单必须提供 approval_code")
    row = conn.execute(
        "SELECT * FROM approval_requests WHERE request_code=?", (approval_code,)
    ).fetchone()
    if not row:
        raise PermissionError(f"审批记录不存在：{approval_code}")
    if row["status"] != "已确认":
        raise PermissionError(f"审批未通过，当前状态为「{row['status']}」")
    return row


def create_work_order(
    *,
    lot_id: str,
    station: str,
    priority: str,
    risk: float,
    action: str,
    approval_code: str | None = None,
    machine_id: str = "未绑定机台",
    pattern_id: str = "",
    pattern_name: str = "",
    severity: str = "",
    checklist: list[str] | str | None = None,
    disposition_plan: list[str] | str | None = None,
    owner: str = "设备维护组",
    spare_parts: str = "",
    evidence: str = "",
    repair_hours: float = 1.5,
    path: Path | str = DB_PATH,
    now: datetime | None = None,
) -> dict:
    now = now or datetime.now()
    checklist_text = checklist if isinstance(checklist, str) else _json(checklist or [], 20_000)
    plan_text = (
        disposition_plan if isinstance(disposition_plan, str) else _json(disposition_plan or [], 20_000)
    )
    with closing(connect(path)) as conn:
        _require_confirmed_approval(conn, approval_code)
        existing = conn.execute(
            "SELECT * FROM work_orders WHERE approval_code=?", (approval_code,)
        ).fetchone()
        if existing:
            return dict(existing)
        prefix = f"WO-{now:%Y%m%d}-"
        code = _next_code(conn, "work_orders", prefix)
        due = now + timedelta(hours=repair_hours)
        conn.execute(
            """INSERT INTO work_orders
               (code, created_at, lot_id, station, priority, risk, action, owner,
                spare_parts, due_at, status, evidence, machine_id, approval_code,
                pattern_id, pattern_name, severity, checklist, disposition_plan,
                before_risk, verification_status, simulation_mode, simulation_notice)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                code,
                now.isoformat(timespec="seconds"),
                lot_id,
                station,
                priority,
                round(float(risk), 4),
                action,
                owner,
                spare_parts,
                due.isoformat(timespec="seconds"),
                "待执行",
                evidence,
                machine_id,
                approval_code,
                pattern_id,
                pattern_name,
                severity,
                checklist_text,
                plan_text,
                round(float(risk), 4),
                "未复测",
                1,
                "演示模拟：不连接真实机台、不执行真实派工，表中的工单状态仅用于流程验证。",
            ),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone())


def list_work_orders(path: Path | str = DB_PATH, limit: int = 100) -> pd.DataFrame:
    with closing(connect(path)) as conn:
        return pd.read_sql_query(
            "SELECT * FROM work_orders ORDER BY created_at DESC LIMIT ?",
            conn,
            params=(limit,),
        )


def get_work_order(code: str, path: Path | str = DB_PATH) -> dict | None:
    with closing(connect(path)) as conn:
        row = conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone()
        return dict(row) if row else None


def transition_work_order(
    code: str, target_status: str, note: str = "", path: Path | str = DB_PATH
) -> dict:
    with closing(connect(path)) as conn:
        row = conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone()
        if not row:
            raise KeyError(f"工单不存在：{code}")
        current = row["status"]
        if target_status not in ALLOWED_TRANSITIONS.get(current, set()):
            raise ValueError(f"非法状态迁移：{current} → {target_status}")
        conn.execute(
            "UPDATE work_orders SET status=?, close_note=? WHERE code=?",
            (target_status, note or row["close_note"], code),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone())


def verify_work_order(
    code: str,
    *,
    after_risk: float,
    threshold: float,
    source: str,
    review_report: str,
    after_lot_id: str = "",
    path: Path | str = DB_PATH,
) -> dict:
    """写入复测结果；只有风险回落至阈值以下才判为复测通过。"""

    with closing(connect(path)) as conn:
        row = conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone()
        if not row:
            raise KeyError(f"工单不存在：{code}")
        before = float(row["before_risk"] if row["before_risk"] is not None else row["risk"])
        after = float(after_risk)
        passed = after <= float(threshold) and after < before
        reduction = 0.0 if before <= 0 else (before - after) / before
        status = "已完成" if passed else "待复测"
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            """UPDATE work_orders SET
               status=?, after_risk=?, risk_reduction=?, verification_status=?,
               verification_source=?, after_lot_id=?, verified_at=?, review_report=?,
               closed_at=?, close_note=?
               WHERE code=?""",
            (
                status,
                round(after, 4),
                round(reduction, 4),
                "模拟复测通过" if passed else "模拟复测未通过",
                source,
                after_lot_id,
                now,
                review_report,
                now if passed else None,
                "演示模拟：" + review_report,
                code,
            ),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone())


def close_work_order(code: str, note: str = "", path: Path | str = DB_PATH) -> dict | None:
    """兼容旧调用；新流程应优先使用 verify_work_order()。"""

    with closing(connect(path)) as conn:
        row = conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone()
        if not row:
            return None
        conn.execute(
            """UPDATE work_orders
               SET status='已完成', closed_at=?, close_note=?, verification_status='人工关闭'
               WHERE code=?""",
            (datetime.now().isoformat(timespec="seconds"), note, code),
        )
        conn.commit()
        return dict(conn.execute("SELECT * FROM work_orders WHERE code=?", (code,)).fetchone())


# ---------------------------------------------------------------- 审计与评价
def log_tool_call(
    *,
    run_id: str,
    step_index: int,
    node: str,
    tool: str,
    tool_doc: str,
    args: dict,
    output: dict,
    summary: str,
    elapsed_ms: int,
    attempt: int,
    ok: bool,
    error: str | None,
    path: Path | str = DB_PATH,
) -> None:
    with closing(connect(path)) as conn:
        conn.execute(
            """INSERT INTO tool_call_logs
               (run_id, created_at, step_index, node, tool, tool_doc, args_json,
                output_json, summary, elapsed_ms, attempt, ok, error)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                run_id,
                datetime.now().isoformat(timespec="seconds"),
                step_index,
                node,
                tool,
                tool_doc,
                _json(args),
                _json(output),
                summary,
                elapsed_ms,
                attempt,
                1 if ok else 0,
                error,
            ),
        )
        conn.commit()


def start_agent_run(
    run_id: str,
    *,
    question: str,
    intent: str,
    thread_id: str = "",
    path: Path | str = DB_PATH,
) -> None:
    with closing(connect(path)) as conn:
        conn.execute(
            """INSERT INTO agent_runs
               (run_id, thread_id, question, intent, status, stage, started_at)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(run_id) DO UPDATE SET
                 question=excluded.question, intent=excluded.intent, stage=excluded.stage""",
            (
                run_id,
                thread_id,
                question,
                intent,
                "running",
                "意图解析",
                datetime.now().isoformat(timespec="seconds"),
            ),
        )
        conn.commit()


def update_agent_run(
    run_id: str,
    *,
    status: str,
    stage: str,
    final_report: str = "",
    path: Path | str = DB_PATH,
) -> None:
    finished = datetime.now().isoformat(timespec="seconds") if status != "waiting_confirmation" else None
    with closing(connect(path)) as conn:
        conn.execute(
            """UPDATE agent_runs SET status=?, stage=?, final_report=?,
               finished_at=COALESCE(?, finished_at) WHERE run_id=?""",
            (status, stage, final_report, finished, run_id),
        )
        conn.commit()


def list_tool_calls(
    path: Path | str = DB_PATH, run_id: str | None = None, limit: int = 1000
) -> pd.DataFrame:
    with closing(connect(path)) as conn:
        if run_id:
            return pd.read_sql_query(
                "SELECT * FROM tool_call_logs WHERE run_id=? ORDER BY id LIMIT ?",
                conn,
                params=(run_id, limit),
            )
        return pd.read_sql_query(
            "SELECT * FROM tool_call_logs ORDER BY id DESC LIMIT ?", conn, params=(limit,)
        )


def list_agent_runs(path: Path | str = DB_PATH, limit: int = 500) -> pd.DataFrame:
    with closing(connect(path)) as conn:
        return pd.read_sql_query(
            "SELECT * FROM agent_runs ORDER BY started_at DESC LIMIT ?", conn, params=(limit,)
        )


def clear_all(path: Path | str = DB_PATH) -> None:
    """清空业务台账，不删除用于评价的审计日志。"""

    with closing(connect(path)) as conn:
        conn.execute("DELETE FROM work_orders")
        conn.execute("DELETE FROM approval_requests")
        conn.commit()

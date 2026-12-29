"""半导体工序异常模式库：规则来自 JSON 配置，运行结果写入 artifacts。"""

from __future__ import annotations

import json
from pathlib import Path

from .config import PATTERN_TEMPLATE_CONFIG, PATTERNS_PATH
from .mapping import PROFILE_LIBRARY, STATIONS, _profile_for


_MODE_CONFIG = json.loads(Path(PATTERN_TEMPLATE_CONFIG).read_text(encoding="utf-8"))
MODE_TEMPLATES = _MODE_CONFIG["modes"]


def _components_for_station(groups: list[dict], station: str) -> tuple[list[str], list[str], list[str]]:
    station_groups = [g for g in groups if g["station"] == station]
    if not station_groups:
        profile = PROFILE_LIBRARY[_profile_for("var_000", station)]
        return (
            [c["component"] for c in profile["possible_components"]],
            [x for c in profile["possible_components"] for x in c["checks"]],
            list(profile["sop_citations"]),
        )
    components, checks, citations = [], [], []
    for group in station_groups:
        for comp in group["possible_components"]:
            if comp["component"] not in components:
                components.append(comp["component"])
            checks.extend(c for c in comp["checks"] if c not in checks)
        citations.extend(c for c in group["sop_citations"] if c not in citations)
    return components, checks, citations


def build_pattern_library(mapping: dict, output_path: Path | str = PATTERNS_PATH) -> dict:
    patterns = []
    for station in STATIONS:
        components, checks, citations = _components_for_station(mapping.get("groups", []), station)
        for mode_id, mode in MODE_TEMPLATES.items():
            patterns.append(
                {
                    "pattern_id": f"{station[-1]}-{mode_id}",
                    "station": station,
                    "mode_id": mode_id,
                    "pattern_name": mode["pattern_name"],
                    "severity": mode["severity"],
                    "severity_score": mode["severity_score"],
                    "possible_components": components,
                    "checklist": checks[:10],
                    "disposition_plan": mode["disposition_plan"],
                    "estimated_hours": mode["estimated_hours"],
                    "sop_citations": citations[:8],
                    "rag_terms": mode["rag_terms"],
                    "mapping_status": mapping.get("mapping_status", "demonstration"),
                    "mapping_verified": bool(mapping.get("verified")),
                }
            )
    payload = {
        "schema_version": "1.0",
        "mapping_status": mapping.get("mapping_status", "demonstration"),
        "verified": bool(mapping.get("verified")),
        "notice": _MODE_CONFIG.get("notice", ""),
        "source": "config/pattern_templates.json + 参数部件映射",
        "patterns": patterns,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


class PatternLibrary:
    def __init__(self, path: Path | str = PATTERNS_PATH):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"未找到异常模式库：{self.path}")
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.patterns = self.data.get("patterns", [])

    def classify(self, contributions: list[dict], station: str) -> str:
        relevant = [
            c
            for c in contributions
            if c.get("group") == station and float(c.get("shap_value", 0.0)) > 0
        ]
        if len(relevant) >= 2:
            return "multi_signal"
        if relevant and max(abs(float(c.get("z_score", 0.0))) for c in relevant) >= 5.0:
            return "sudden_jump"
        return "single_signal"

    def match(self, station: str, contributions: list[dict]) -> dict:
        mode_id = self.classify(contributions, station)
        pattern = next(
            (
                p
                for p in self.patterns
                if p["station"] == station and p["mode_id"] == mode_id
            ),
            None,
        )
        if pattern is None:
            mode = MODE_TEMPLATES[mode_id]
            pattern = {
                "pattern_id": f"{station[-1]}-{mode_id}",
                "station": station,
                "mode_id": mode_id,
                "pattern_name": mode["pattern_name"],
                "severity": mode["severity"],
                "severity_score": mode["severity_score"],
                "possible_components": [],
                "checklist": [],
                "disposition_plan": mode["disposition_plan"],
                "estimated_hours": mode["estimated_hours"],
                "sop_citations": [],
                "rag_terms": mode["rag_terms"],
                "mapping_verified": False,
            }
        return dict(pattern)

    def joint_query(self, pattern: dict, parameter_group: str) -> str:
        return (
            f"{pattern.get('station', '')} {parameter_group} "
            f"{pattern.get('pattern_name', '')} {pattern.get('rag_terms', '')}"
        ).strip()

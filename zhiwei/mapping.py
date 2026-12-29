"""参数组 → 可能部件 → 核查动作 → SOP 映射层。

规则来源是 config/parameter_profiles.json，Python 只负责加载、匹配与输出。
正式设备点表核验前，所有结果均标记为 demonstration，避免把匿名信号写成真实故障分类。
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import MAPPING_PATH, PARAMETER_PROFILE_CONFIG


def _load_profile_config(path: Path | str = PARAMETER_PROFILE_CONFIG) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


_PROFILE_CONFIG = _load_profile_config()
PROFILE_LIBRARY: dict[str, dict[str, Any]] = _PROFILE_CONFIG["profiles"]
PROFILE_ORDER = list(PROFILE_LIBRARY)
STATIONS = [f"工序站{letter}" for letter in "ABCDEFGHIJKL"]


def _profile_for(feature: str, station: str) -> str:
    """稳定的演示分组规则；不声称对应真实物理参数。"""

    digits = "".join(ch for ch in feature if ch.isdigit())
    feature_no = int(digits or 0)
    station_idx = "ABCDEFGHIJKL".find(station[-1])
    return PROFILE_ORDER[(feature_no + max(station_idx, 0)) % len(PROFILE_ORDER)]


def _feature_importance(model) -> dict[str, float]:
    names = list(model.feature_names)
    vectors = [
        getattr(est, "feature_importances_", None)
        for est in (getattr(model, "estimators", None) or [])
    ]
    vectors = [v for v in vectors if v is not None and len(v) == len(names)]
    if vectors:
        values = sum(v.astype(float) for v in vectors) / len(vectors)
    else:
        values = [1.0 / len(names)] * len(names)
    total = float(sum(values)) or 1.0
    return {name: float(value) / total for name, value in zip(names, values)}


def build_demo_mapping(model, output_path: Path | str = MAPPING_PATH, top_n: int = 30) -> dict:
    """读取模型 Top-N 重要特征，按工序站和参数组生成 JSON 映射表。"""

    importances = _feature_importance(model)
    top = sorted(importances.items(), key=lambda item: item[1], reverse=True)[:top_n]
    rank = {feature: idx + 1 for idx, (feature, _) in enumerate(top)}
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for feature, importance in top:
        station = model.preprocess.group_of(feature)
        profile = _profile_for(feature, station)
        grouped[(station, profile)].append(
            {
                "feature": feature,
                "importance": round(float(importance), 8),
                "importance_rank": rank[feature],
            }
        )

    groups = []
    feature_index: dict[str, dict] = {}
    for idx, ((station, profile), signals) in enumerate(grouped.items(), start=1):
        template = PROFILE_LIBRARY[profile]
        group = {
            "group_id": f"PG-{idx:03d}",
            "station": station,
            "profile_key": profile,
            "parameter_group": template["parameter_group"],
            "mapping_status": _PROFILE_CONFIG.get("mapping_status", "demonstration"),
            "verified": bool(_PROFILE_CONFIG.get("verified", False)),
            "signals": sorted(signals, key=lambda item: -item["importance"]),
            "possible_components": template["possible_components"],
            "sop_citations": template["sop_citations"],
            "preplan": template["preplan"],
            "estimated_hours": template["estimated_hours"],
        }
        groups.append(group)
        for signal in signals:
            feature_index[signal["feature"]] = {
                "group_id": group["group_id"],
                "station": station,
                "parameter_group": template["parameter_group"],
                "profile_key": profile,
            }

    station_defaults = {
        station: {
            "profile_key": _profile_for("var_000", station),
            "parameter_group": PROFILE_LIBRARY[_profile_for("var_000", station)]["parameter_group"],
        }
        for station in STATIONS
    }
    payload = {
        "schema_version": "1.0",
        "mapping_status": _PROFILE_CONFIG.get("mapping_status", "demonstration"),
        "verified": bool(_PROFILE_CONFIG.get("verified", False)),
        "notice": _PROFILE_CONFIG.get("notice", ""),
        "source": "model.feature_importances_ averaged across ensemble + config/parameter_profiles.json",
        "top_n": int(top_n),
        "groups": groups,
        "feature_index": feature_index,
        "station_defaults": station_defaults,
    }
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


class ParameterComponentMapper:
    """加载 JSON 映射并输出可能部件、核查清单和依据。"""

    def __init__(self, path: Path | str = MAPPING_PATH):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"未找到参数部件映射表：{self.path}")
        self.data = json.loads(self.path.read_text(encoding="utf-8"))
        self.groups = {g["group_id"]: g for g in self.data.get("groups", [])}

    @property
    def verified(self) -> bool:
        return bool(self.data.get("verified"))

    @property
    def status_label(self) -> str:
        return "已核验映射" if self.verified else "演示映射（待设备点表核验）"

    def resolve(
        self, contributions: list[dict], station_hint: str = "", limit_groups: int = 3
    ) -> dict:
        positive = [c for c in contributions if float(c.get("shap_value", 0.0)) > 0]
        matched: dict[str, dict] = {}
        unmatched: list[dict] = []
        for c in positive:
            hit = self.data.get("feature_index", {}).get(c.get("feature"))
            if not hit:
                unmatched.append(c)
                continue
            group = self.groups[hit["group_id"]]
            item = matched.setdefault(
                group["group_id"], {"group": group, "signals": [], "contribution": 0.0}
            )
            item["signals"].append(
                {
                    "feature": c["feature"],
                    "shap_value": c.get("shap_value"),
                    "z_score": c.get("z_score"),
                }
            )
            item["contribution"] += max(float(c.get("shap_value", 0.0)), 0.0)

        selected = sorted(matched.values(), key=lambda item: -item["contribution"])[:limit_groups]
        parameter_groups, components, checklist, citations, plans, hours = [], [], [], [], [], []
        for item in selected:
            group = item["group"]
            for comp in group["possible_components"]:
                components.append(
                    {
                        "component": comp["component"],
                        "station": group["station"],
                        "parameter_group": group["parameter_group"],
                        "checks": comp["checks"],
                        "status": "可能部件（演示假设，待验证）",
                    }
                )
                checklist.extend(c for c in comp["checks"] if c not in checklist)
            citations.extend(c for c in group["sop_citations"] if c not in citations)
            plans.extend(p for p in group["preplan"] if p not in plans)
            hours.append(float(group["estimated_hours"]))
            parameter_groups.append(
                {
                    "group_id": group["group_id"],
                    "station": group["station"],
                    "parameter_group": group["parameter_group"],
                    "matched_signals": item["signals"],
                    "mapping_status": group["mapping_status"],
                    "verified": group["verified"],
                }
            )

        if not parameter_groups:
            defaults = self.data.get("station_defaults", {})
            station = station_hint if station_hint in defaults else next(iter(defaults), "工序站A")
            profile = PROFILE_LIBRARY.get(
                defaults.get(station, {}).get("profile_key", "electrical_signal"),
                next(iter(PROFILE_LIBRARY.values())),
            )
            parameter_groups.append(
                {
                    "group_id": "STATION-DEFAULT",
                    "station": station,
                    "parameter_group": profile["parameter_group"],
                    "matched_signals": [
                        {
                            "feature": c.get("feature"),
                            "shap_value": c.get("shap_value"),
                            "z_score": c.get("z_score"),
                        }
                        for c in unmatched[:3]
                    ],
                    "mapping_status": "demonstration",
                    "verified": False,
                    "confidence": "低",
                }
            )
            for comp in profile["possible_components"]:
                components.append(
                    {
                        "component": comp["component"],
                        "station": station,
                        "parameter_group": profile["parameter_group"],
                        "checks": comp["checks"],
                        "status": "低置信度演示候选（信号未进入映射表）",
                    }
                )
                checklist.extend(c for c in comp["checks"] if c not in checklist)
            citations.extend(profile["sop_citations"])
            plans.extend(profile["preplan"])
            hours.append(float(profile["estimated_hours"]))

        return {
            "mapping_status": self.data.get("mapping_status", "demonstration"),
            "verified": self.verified,
            "status_label": self.status_label,
            "notice": self.data.get("notice", ""),
            "source": self.data.get("source", ""),
            "parameter_groups": parameter_groups,
            "possible_components": components[:9],
            "checklist": checklist[:10],
            "preplan": plans[:6],
            "sop_citations": citations[:8],
            "estimated_hours_max": max(hours) if hours else 1.5,
        }

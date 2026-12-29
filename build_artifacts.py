"""从已训练模型生成 Top-N 参数映射表与异常模式库。"""

from __future__ import annotations

import json

from zhiwei.config import MAPPING_PATH, PATTERNS_PATH
from zhiwei.mapping import build_demo_mapping
from zhiwei.model import RiskModel
from zhiwei.patterns import build_pattern_library


def main() -> None:
    model = RiskModel.load()
    mapping = build_demo_mapping(model, MAPPING_PATH, top_n=30)
    patterns = build_pattern_library(mapping, PATTERNS_PATH)
    print(
        json.dumps(
            {
                "mapping": str(MAPPING_PATH),
                "mapped_groups": len(mapping["groups"]),
                "mapped_features": len(mapping["feature_index"]),
                "patterns": str(PATTERNS_PATH),
                "pattern_count": len(patterns["patterns"]),
                "mapping_status": mapping["mapping_status"],
                "verified": mapping["verified"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

"""所有方案的统一出口与统一描述。

无论上游输出什么格式，适配器都必须产出 ``outputs/<method>/pred_coco.json``（COCO results 格式）
并转换成 ``MethodResult``，评测与报告只认这两样，从而保证不同方案可比。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MethodResult:
    """一次「方案 × 数据集」的运行结果。

    字段
    ----
    method: 方案名（与 ``outputs/<method>/``、``docs/methods/<method>/`` 一致）。
    dataset: 数据集名（与 ``data/processed/`` 下的集合名一致）。
    metrics: 统一指标，键名必须来自 docs/io_contract.md §5。
    artifacts: 产物路径，相对仓库根（如 ``outputs/<method>/pred_coco.json``）。
    notes: 失败模式、计时口径、许可等补充说明。
    """

    method: str
    dataset: str
    metrics: dict[str, float]
    artifacts: dict[str, str] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "dataset": self.dataset,
            "metrics": dict(self.metrics),
            "artifacts": dict(self.artifacts),
            "notes": self.notes,
        }

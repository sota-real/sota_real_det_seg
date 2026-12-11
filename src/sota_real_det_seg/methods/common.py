"""方案适配器公共部分：COCO 词表 → 统一类别映射，以及产物落盘。

闭集模型（YOLO / RF-DETR）只认识 COCO 的 80 类；本项目 5 个统一类别里只有
truck / train / boat 与 COCO 同名（machinery、storage tank 属于开放词表才能检的工业专有类）。
因此闭集模型在这两类上必然 0 分 —— 这是结论，不是 bug，报告里单独说明。
"""

from __future__ import annotations

import json
from pathlib import Path

# COCO 类别名 → 本项目统一类别 id（只有同名类可映射）
COCO_NAME_TO_UNIFIED: dict[str, int] = {"truck": 1, "train": 2, "boat": 3}
# SAM 3 文本提示：统一类别 → 英文提示（一个类别可用多个近义提示，结果合并到同一类）
SAM3_PROMPTS: dict[int, list[str]] = {
    1: ["truck"],
    2: ["train"],
    3: ["ship"],
    4: ["excavator", "bulldozer", "forklift", "tractor"],
    5: ["storage tank", "fuel tank"],
}


def write_outputs(out_dir: Path, preds: list[dict], timings: dict, notes: str = "") -> None:
    """统一落盘：pred_coco.json + timings.json。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "pred_coco.json").write_text(json.dumps(preds), encoding="utf-8")
    (out_dir / "timings.json").write_text(json.dumps(timings, ensure_ascii=False, indent=2), encoding="utf-8")
    if notes:
        (out_dir / "notes.txt").write_text(notes, encoding="utf-8")


def load_timings(out_dir: Path) -> dict:
    path = out_dir / "timings.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}

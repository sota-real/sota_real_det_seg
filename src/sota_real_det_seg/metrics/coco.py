"""统一评测：所有方案都产出 COCO results，用同一套 pycocotools COCOeval 计算指标。

指标命名（写进 docs/io_contract.md §5）：
    box_ap, box_ap50, box_ap75        框检测 AP（IoU 0.50:0.95 / 0.50 / 0.75）
    mask_ap, mask_ap50, mask_ap75     实例掩模 AP
    box_ap_coco3, mask_ap_coco3       只在 COCO 预训练词表同名类别上的 AP（保证闭集模型可比）
    ap_<category>                     逐类别 mask AP（便于看工业专有类的差距）
"""

from __future__ import annotations

import contextlib
import io
import json
from pathlib import Path

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# 与 COCO 预训练词表同名的类别 id（truck / train / boat）；闭集模型只可能在这些类上得分
COCO_OVERLAP_NAMES = {"truck", "train", "boat"}


def load_gt(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _eval_once(gt: COCO, preds: list[dict], iou_type: str, cat_ids: list[int] | None = None) -> dict[str, float]:
    if not preds:
        return {}
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(preds)
        ev = COCOeval(gt, dt, iou_type)
        if cat_ids:
            ev.params.catIds = cat_ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    keys = ("ap", "ap50", "ap75", "ap_small", "ap_medium", "ap_large")
    return {k: float(v) for k, v in zip(keys, ev.stats[:6]) if v > -1}


def evaluate(pred_path: str | Path, gt_path: str | Path) -> dict[str, float]:
    """计算一套 COCO 指标（框 + 掩模 + COCO 同名子集 + 逐类）。"""
    preds = json.loads(Path(pred_path).read_text(encoding="utf-8"))
    gt = COCO(str(gt_path))
    metrics: dict[str, float] = {}
    for iou_type, prefix in (("bbox", "box"), ("segm", "mask")):
        stats = _eval_once(gt, preds, iou_type)
        for key, value in stats.items():
            metrics[f"{prefix}_{key}"] = round(value, 4)

    overlap_ids = [c["id"] for c in gt.dataset["categories"] if c["name"] in COCO_OVERLAP_NAMES]
    for iou_type, prefix in (("bbox", "box"), ("segm", "mask")):
        stats = _eval_once(gt, preds, iou_type, cat_ids=overlap_ids)
        if "ap" in stats:
            metrics[f"{prefix}_ap_coco3"] = round(stats["ap"], 4)
            metrics[f"{prefix}_ap50_coco3"] = round(stats["ap50"], 4)

    for cat in gt.dataset["categories"]:
        stats = _eval_once(gt, preds, "segm", cat_ids=[cat["id"]])
        metrics[f"ap_{cat['name'].replace(' ', '_')}"] = round(stats.get("ap", 0.0), 4)
    return metrics


def summarize_counts(gt_path: str | Path) -> dict[str, int]:
    """每个类别的 GT 实例数（报告里必须写支撑数，20 张样本量小）。"""
    data = load_gt(gt_path)
    names = {c["id"]: c["name"] for c in data["categories"]}
    counts: dict[str, int] = {name: 0 for name in names.values()}
    for ann in data["annotations"]:
        counts[names[ann["category_id"]]] += 1
    return counts

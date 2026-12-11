"""统一指标（见 metrics/coco.py）。"""

from sota_real_det_seg.metrics.coco import evaluate, load_gt, summarize_counts

__all__ = ["evaluate", "load_gt", "summarize_counts"]

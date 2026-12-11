"""方案适配器：每个 ``run(...)`` 都产出 ``outputs/<method>/pred_coco.json`` + ``timings.json``。"""

from sota_real_det_seg.methods import rfdetr_seg, sam3, yolo

__all__ = ["rfdetr_seg", "sam3", "yolo"]

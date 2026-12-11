# 数据与产物

| 类型 | 路径 |
|---|---|
| 输入 | `data/processed/industrial20/images/` + `annotations.json` |
| 预测 | `outputs/yolo26s_seg/pred_coco.json` |
| 计时 | `outputs/yolo26s_seg/timings.json` |
| 归档指标 | `docs/methods/yolo26s_seg/results/metrics.json` |

与 YOLOv8s 共用同一份数据与后处理（`methods/yolo.py`），因此两者指标可直接比较。

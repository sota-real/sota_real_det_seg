# YOLOv8s-seg · 实测结果

| box AP | box AP50 | mask AP | mask AP50 | mask AP（3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.419 | 0.491 | 0.310 | 0.471 | 0.517 | 0.0074 | 0.226 GB |

- 原始指标：`metrics.json`（由 `outputs/yolov8s_seg/metrics.json` 归档）。
- 计时口径：单张 `predict`（含预处理 + NMS），预热后中位数，FP16。
- 图见 [docs/figures](../../../figures/)；跨方案对比见根 [README.md](../../../../README.md)。

## 失败样本

| 样本 | 现象 | 原因 |
|---|---|---|
| machinery / storage tank 全部 | AP = 0 | COCO 词表没有这两类，结构上不可达 |
| 000000419882（编组场） | train AP 低 | 长条车厢 + 强逆光，框回归偏差大 |

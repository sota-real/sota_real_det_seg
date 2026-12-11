# YOLO26s-seg · 实测结果

| box AP | box AP50 | mask AP | mask AP50 | mask AP（3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.369 | 0.471 | 0.283 | 0.456 | 0.472 | 0.0080 | 0.226 GB |

- 原始指标：`metrics.json`（由 `outputs/yolo26s_seg/metrics.json` 归档）。
- 计时口径：单张端到端推理（含预处理，NMS-free），预热后中位数，FP16。

## 失败样本

| 样本 | 现象 | 原因 |
|---|---|---|
| machinery / storage tank 全部 | AP = 0 | COCO 词表缺口 |
| 000000394589 / 编组场 | train 漏检多 | 车厢密集遮挡 |

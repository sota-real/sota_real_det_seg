# RF-DETR-Seg-2XL · 实测结果

| box AP | box AP50 | mask AP | mask AP50 | mask AP（3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.427 | 0.503 | 0.408 | 0.511 | **0.681** | 0.0465 | 0.388 GB |

- 原始指标：`metrics.json`（由 `outputs/rfdetr_seg_2xl/metrics.json` 归档）。
- 计时口径：`model.predict` 端到端（含预处理与掩模后处理），预热后中位数，FP16。

## 失败样本

| 样本 | 现象 | 原因 |
|---|---|---|
| machinery / storage tank 全部 | AP = 0 | COCO 词表缺口 |
| 000000356298（集装箱 + 罐体） | storage tank 漏检 | 罐体不在 COCO 类里，只检到 train |

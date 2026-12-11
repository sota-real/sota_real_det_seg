# YOLO26s-seg — 单方案报告

> **一句话**：Ultralytics 2026 端到端（NMS-free）实例分割，本数据 mask AP 0.283、单张 8.0 ms；
> 在 20 张样本上与 YOLOv8s 差异不显著，**不能据此认为 YOLO26 更差**。

| | |
|---|---|
| 论文 / 代码 | Ultralytics YOLO26 · <https://docs.ultralytics.com/models/yolo26/> |
| 权重 | `/home/hrzn/D/models/seg_models/yolo26s-seg.pt`（10.4 M 参数，AGPL-3.0） |
| 输入 | RGB 图，640×640 |
| 输出 | 实例框 + 掩模（原生端到端，无 NMS） |
| 适配器 | `src/sota_real_det_seg/methods/yolo.py` |

## 方法

YOLO26 用端到端检测头去掉 NMS，官方报告 COCO 40.9–57.5 mAP（1.7–11.8 ms T4 TensorRT）。
本项目的适配器与 YOLOv8 完全共用（同一份映射与后处理），因此两者可直接横比。

## 实测（industrial20，20 图 / 62 实例）

| box AP | box AP50 | mask AP | mask AP50 | mask AP（COCO 3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.369 | 0.471 | 0.283 | 0.456 | 0.472 | 0.0080 | 0.226 GB |

- 逐类 mask AP：truck 0.535 / train 0.382 / boat 0.500 / machinery 0 / storage tank 0。
- 原始指标：[results/metrics.json](results/metrics.json)。

## 优点 / 局限

**优点**：NMS-free，端到端延迟稳定（无 NMS 参数敏感性）；与 YOLOv8 共用同一套部署链路。

**局限**：与 YOLOv8s 相比在本数据上小幅回退（−0.027 mask AP），但 20 图样本不足以判定趋势；
词表缺口与 YOLOv8 相同。

## 适用场景

需要端到端确定性延迟的产线；类别在 COCO 词表内。

## 复现

```bash
PYTHONPATH=src .venv/bin/python -m sota_real_det_seg.cli.main eval --methods yolo26s_seg
```

## 已知问题

- 官方论文指标（COCO 47.7 AP50）与本数据不可比：本数据是重工业子集，且只评 3 个可用类别。

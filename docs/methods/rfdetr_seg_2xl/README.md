# RF-DETR-Seg-2XL — 单方案报告

> **一句话**：Roboflow 2026 实时实例分割 SOTA（Apache 2.0）。本数据 mask AP **0.408**、
> COCO 同名 3 类 mask AP **0.681**（四个方案里最高），单张 46.5 ms。

| | |
|---|---|
| 论文 / 代码 | RF-DETR · <https://github.com/roboflow/rf-detr> · <https://arxiv.org/abs/2511.09554> |
| 权重 | `~/.cache/roboflow/models/rf-detr-seg-xxlarge.pt`（38.6 M 参数，Apache-2.0） |
| 输入 | RGB 图，768×768（2XL） |
| 输出 | 实例框 + 二值掩模（原图尺寸） |
| 适配器 | `src/sota_real_det_seg/methods/rfdetr_seg.py` |

## 方法

RF-DETR-Seg 以 DINOv2 为骨干的 DETR 变体，用 NAS 搜出的尺寸族；2XL 是公开 Apache 2.0 版本里最大的
分割尺寸（COCO mask AP 49.9，官方 T4 21.8 ms）。适配器把 `class_id`（COCO **1-based** id）
转成类名后再映射到统一类别，并把掩模编码成 COCO RLE。

## 实测（industrial20，20 图 / 62 实例）

| box AP | box AP50 | mask AP | mask AP50 | mask AP（COCO 3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.427 | 0.503 | 0.408 | 0.511 | **0.681** | 0.0465 | 0.388 GB |

- 逐类 mask AP：truck 0.617 / train 0.524 / boat 0.900 / machinery 0 / storage tank 0。
- 原始指标：[results/metrics.json](results/metrics.json)。

## 优点 / 局限

**优点**：词表内类别上框与掩模都强于 YOLO 系（mask AP 0.408 vs 0.310）；Apache 2.0 可商用；
46 ms 仍在实时区间。

**局限**：词表固定（COCO 80 类），工业专有类为 0；延迟约为 YOLOv8s 的 6 倍；
`RFDETRSeg2XLarge` 默认不走 `inference()` 优化路径，官方提示延迟会偏高。

## 适用场景

类别已知、需要更高掩模质量且可接受 ~50 ms 的产线视觉；商用闭源项目。

## 复现

```bash
PYTHONPATH=src .venv/bin/python -m sota_real_det_seg.cli.main eval --methods rfdetr_seg_2xl
```

## 已知问题

- `model.class_names` 是 0-based 列表，而 `det.class_id` 是 1-based COCO id，**必须 `class_names[ci-1]`**；
  按列表下标取会整体错位（曾导致 truck 被标成 boat、AP 掉到 0.02）。
- `rfdetr` 包没有 `__version__` 属性，版本需从 `importlib.metadata.version("rfdetr")` 读。

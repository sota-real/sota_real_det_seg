# YOLOv8s-seg — 单方案报告

> **一句话**：COCO 预训练的闭集实例分割小模型，本数据上 mask AP 0.310，单张 **7.4 ms**，是本项目速度/显存基线。

| | |
|---|---|
| 论文 / 代码 | Ultralytics YOLOv8 · <https://docs.ultralytics.com/models/yolov8/> |
| 权重 | `/home/hrzn/D/models/seg_models/yolov8s-seg.pt`（11.8 M 参数，AGPL-3.0） |
| 输入 | RGB 图，letterbox 到 640×640 |
| 输出 | 实例框 + 掩模（反变换回原图） |
| 适配器 | `src/sota_real_det_seg/methods/yolo.py` |

## 方法

YOLOv8-seg 在 COCO 80 类上用检测头 + 原型掩模分支联合训练。适配器只保留能映射到本项目统一类别的
输出（`truck / train / boat`），其余 77 类丢弃；`machinery` 与 `storage tank` 不在词表内，结构上无法输出。

## 实测（industrial20，20 图 / 62 实例）

| box AP | box AP50 | mask AP | mask AP50 | mask AP（COCO 3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.419 | 0.491 | 0.310 | 0.471 | 0.517 | **0.0074** | **0.23 GB** |

- 计时口径：`model.predict` 单张（含预处理 + NMS），预热 1 张后取中位数；FP16，batch=1。
- 原始指标：[results/metrics.json](results/metrics.json)（`outputs/yolov8s_seg/metrics.json` 归档）。
- 逐类 mask AP：truck 0.548 / train 0.404 / boat 0.600 / machinery 0 / storage tank 0。

## 优点 / 局限

**优点**：速度与显存最优；掩模在词表内类别上与 RF-DETR 差距不大（0.517 vs 0.681）；部署最成熟。

**局限**：词表固定，工程机械 / 工业设施完全检不到；train 这类长条形、遮挡多的目标 AP 明显偏低（0.404）。

## 适用场景

产线实时质检、边缘设备、类别已知且都在 COCO 词表内。

## 复现

```bash
PYTHONPATH=src .venv/bin/python -m sota_real_det_seg.cli.main eval --methods yolov8s_seg
```

## 已知问题

- `half=True` 在 Ultralytics 8.4 已弃用（提示改用 `quantize`），当前仍可用，后续升级需改。
- 小目标（< 32²）在本数据被 `MIN_AREA=2500` 过滤掉，未参与评测。

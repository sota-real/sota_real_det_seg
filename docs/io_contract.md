# IO 契约 — 输入 / 输出 / 坐标 / 产物 / 指标

新增方案必须遵守本文件，否则指标不可比。

## 1 坐标系与单位

- 输入：单张 RGB 图，像素坐标，原点左上。
- `bbox`：`[x, y, w, h]`，**绝对像素**，`x/y` 为左上角；不归一化、不缩放。
- `segmentation`：COCO RLE，`{"size": [h, w], "counts": "<压缩串>"}`，**尺寸必须等于原图**。
- 掩模与框必须来自同一坐标系；模型输入是 640 / 768 / 1008 时要先反变换回原图尺寸。

## 2 输入

| 字段 | 类型 | 说明 |
|---|---|---|
| `images/` | 目录 | 文件名即 `<image_id>.jpg`（LVIS/COCO 数字 id，前导 0 保留） |
| `annotations.json` | COCO 格式 | 固定 5 类，`id` 与文件名数字一致 |
| `variant` | str | 本数据集暂无变体（预留） |

## 3 输出（统一出口）

每个方案写 `outputs/<method>/`：

```
outputs/<method>/
├── pred_coco.json    # COCO results: [{image_id, category_id, bbox, score, segmentation}]
├── timings.json      # {per_image_s, median_s, mean_s, load_s, vram_peak_gb, device, ...}
├── metrics.json      # MethodResult.to_dict()（CLI 计算后写入）
└── prompts.json      # 仅 SAM 3：类别 → 文本提示
```

`MethodResult`（`src/sota_real_det_seg/types.py`）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `method` | str | 方案名，与目录一致 |
| `dataset` | str | `industrial20` |
| `metrics` | dict[str, float] | 键名见 §5 |
| `artifacts` | dict[str, str] | 产物路径（相对仓库根） |
| `notes` | str | 计时口径 / 覆盖缺口 / 许可 |

## 4 统一类别

| id | 名称 | 来源 LVIS 类 | COCO 词表同名 |
|---|---|---|---|
| 1 | truck | truck, pickup_truck, trailer_truck, tow_truck, garbage_truck | 是 |
| 2 | train | train_(railroad_vehicle), bullet_train | 是 |
| 3 | boat | boat, cargo_ship | 是 |
| 4 | machinery | forklift, bulldozer, power_shovel, tractor | **否** |
| 5 | storage tank | tank_(storage_vessel) | **否** |

闭集模型（YOLO / RF-DETR）只允许输出 1–3；4–5 记 0 并在报告里写明是**词表缺口**。

## 5 指标字段

| 字段 | 方向 | 说明 |
|---|---|---|
| `mask_ap` / `box_ap` | ↑ | IoU 0.50:0.95 的 AP（主指标） |
| `mask_ap50` / `box_ap50` / `*_ap75` | ↑ | 固定 IoU 阈值 |
| `mask_ap_coco3` / `box_ap_coco3` | ↑ | 只在 COCO 同名 3 类上，闭集模型可比口径 |
| `ap_<category>` | ↑ | 逐类掩模 AP（`storage_tank` 用下划线） |
| `inference_s_per_image` | ↓ | 单张中位数（预热后，不含权重加载；SAM 3 含全部文本提示） |
| `load_s` | ↓ | 权重加载 + 首次前向 |
| `vram_peak_gb` | — | `max_memory_allocated` 峰值 |

## 6 新增方案的最小要求

1. 适配器 `src/sota_real_det_seg/methods/<name>.py`，`run(...)` 写 `pred_coco.json` + `timings.json`；
2. 在 `cli/main.py::METHODS` 注册；
3. 跑全量并 `cli eval` 生成 `metrics.json`（自动归档到 `docs/methods/<name>/results/`）；
4. 建 `docs/methods/<name>/` 四件套：方法 / 实测 / 局限 / 复现 / 许可；
5. 更新根 README 榜单与 `docs/metrics/raw/summary.json`。

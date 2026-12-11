# 项目概况 — sota_real_det_seg

> 本页说明**这个实验台是什么、数据从哪来、怎么评测与复现**。
> 当前结论、榜单与图像证据在根目录汇总报告：[../README.md](../README.md)。

## 1 定位

`sota_real` 系列中的 **检测 / 实例分割** 方向。要回答的工程问题：
**在重工业场景里，「闭集检测器（YOLO / RF-DETR）」与「开放词表分割大模型（SAM 3）」的识别能力与掩模质量差多少，
差在什么维度上**（精度 / 类目覆盖 / 速度 / 显存）。

按维度维护结论，不给单一总分：类目覆盖、已知类精度、速度、显存各自有最优解。

## 2 任务定义

- 输入：单张 RGB 图（COCO 尺度，长边 640 px 左右）。
- 输出：每个实例的 `bbox` + `segmentation`（COCO RLE），统一为 5 类：
  `truck / train / boat / machinery / storage tank`。
- 真值：LVIS val 多边形标注（人工标注，非模型伪标签），面积 < 2500 px² 的实例剔除。
- 约束：闭集模型（YOLO / RF-DETR）只能输出 COCO 80 类中的同名类，其余类别结构上不可达。

## 3 数据

| 数据集 | 规模 | 内容 | 说明 |
|---|---|---|---|
| `industrial20` | 20 图 / 62 实例 | 自卸车、挖掘机平板运输、拖拉机、货运列车、集装箱平车、卧式储罐、重卡 | LVIS val 中人工目检挑选的重工业场景 |

- 来源：图片 `images.cocodataset.org`（COCO train2017 / val2017），标注 `lvis_v1_val.json`（LVIS v1.0，CC BY 4.0）。
- 逐图 URL / 字节数 / SHA256 见 `data/raw/SOURCES.json`。
- 预览：`docs/figures/data_industrial20.jpg`。

**为什么不用 COCO val2017 1000 张子集**：COCO 只有 truck / train / boat 三个与工业相关的类，
没有工程机械与工业设施类，无法回答「重工业识别」的问题。LVIS 在同一批 COCO 图片上补了这些类。

## 4 评测口径

| 指标 | 定义 | 方向 | 备注 |
|---|---|---|---|
| `mask_ap` | 掩模 AP，IoU 0.50:0.95，pycocotools COCOeval | ↑ | 主指标 |
| `mask_ap50` | 掩模 AP@0.50 | ↑ | 次指标 |
| `box_ap` / `box_ap50` | 框 AP / AP@0.50 | ↑ | 看「识别」与「掩模」的差距 |
| `mask_ap_coco3` | 只在 truck / train / boat 上算的掩模 AP | ↑ | 闭集模型的可比口径 |
| `ap_<category>` | 逐类掩模 AP | ↑ | 看工业专有类的覆盖 |
| `inference_s_per_image` | 单张推理中位数，预热后 | ↓ | 不含权重加载；SAM 3 含 7 个文本提示 |
| `vram_peak_gb` | `torch.cuda.max_memory_allocated()` 峰值 | — | 不含 CUDA 上下文 |

判定规则见 [../AGENTS.md](../AGENTS.md) §6。

## 5 流水线

```
data/processed/industrial20/{images,annotations.json}
   │
   ├─► yolov8s_seg / yolo26s_seg   (Ultralytics, COCO 词表)
   ├─► rfdetr_seg_2xl              (RF-DETR-Seg-2XL, COCO 词表)
   └─► sam3_1                      (文本提示 × 7，开放词表)
        │
        └─► outputs/<method>/{pred_coco.json, timings.json, metrics.json}
              └─► COCOeval 统一评测 → docs/metrics/raw/summary.json
```

所有方案统一产出 COCO results（见 [io_contract.md](io_contract.md)），再进同一套 `metrics/coco.py`。

## 6 目录结构

```
sota_real_det_seg/
├── README.md                 # 汇总报告（先看这个）
├── AGENTS.md                 # 维护手册 / 评测契约 / checklist
├── docs/
│   ├── overview.md           # 本页
│   ├── io_contract.md        # 输入 / 输出 / 指标契约
│   ├── methods/<name>/       # 每个方案：README + paper/ + results/ + data/
│   ├── appendix/             # 未进榜 / 未实测（含钢板缺陷方向的说明）
│   ├── upstream/             # 上游 README / 权重 / 许可
│   ├── figures/              # 共享图 + INDEX.md
│   ├── metrics/raw/          # summary.json
│   └── papers/               # 背景论文
├── data/raw/  data/processed/
├── src/sota_real_det_seg/    # paths / types / metrics / methods / cli
├── scripts/                  # build_dataset / fetch_data / render_figures / make_figures
├── tests/
└── outputs/  weights/        # 运行产物 / 权重（不入库）
```

## 7 复现

```bash
uv sync --extra dev
python scripts/fetch_data.py --check
python scripts/build_dataset.py build
PYTHONPATH=src uv run python -m sota_real_det_seg.cli.main eval
PYTHONPATH=src uv run python -m sota_real_det_seg.cli.main report
PYTHONPATH=src uv run pytest tests -q
```

SAM 3.1 需要独立环境与预测脚本（本仓库不包含）：`$SOTA_REAL_DET_SEG_A_MODEL_DOWN/sam3/{setup_env.sh,download.sh,predict_coco.py}`。

## 8 相关文档

| 想了解 | 读这份 |
|---|---|
| 当前哪个方案最好 | [../README.md](../README.md) |
| 输入 / 输出 / 指标字段 | [io_contract.md](io_contract.md) |
| 某个方案的做法、实测、局限 | [methods/](methods/) |
| 为什么没有钢板缺陷类 | [appendix/README.md](appendix/README.md) |
| 上游资料与许可 | [upstream/](upstream/) |

## 9 许可

- 本项目代码 MIT（[LICENSE](../LICENSE)）。
- 数据：COCO 图片（Flickr 原图许可，见每张图 URL）+ LVIS 标注 CC BY 4.0。
- 权重：YOLOv8 / YOLO26 **AGPL-3.0**（商用需 Ultralytics 授权）；RF-DETR-Seg Apache 2.0；
  SAM 3.1 为 SAM License（研究可用，商用需自行确认条款）。

# SAM 3.1 — 单方案报告

> **一句话**：Meta 开放词表「概念分割」模型，用文本提示即可检/分割任意工业类。
> 本数据 mask AP **0.548**（四个方案最高），并能唯一覆盖 machinery（0.564）与 storage tank（0.858）；
> 代价是单张 **0.94 s**、**4.69 GB** 显存（7 个文本提示）。

| | |
|---|---|
| 论文 / 代码 | SAM 3: Segment Anything with Concepts · <https://github.com/facebookresearch/sam3> · arXiv 2511.16719 |
| 权重 | `/home/hrzn/D/models/seg_models/sam3.1/sam3.1_multiplex.pt`（3.5 GB，SAM License） |
| 输入 | RGB 图，1008×1008；**文本提示**（可多提示合并到同一类） |
| 输出 | 实例框 + 掩模 + 置信度 |
| 适配器 | `src/sota_real_det_seg/methods/sam3.py` → 子进程调用 `a_model_down/sam3/predict_coco.py` |

## 方法

SAM 3 = DETR 式检器（文本 / 几何 / 图像范例提示）+ SAM 2 跟踪器，共享视觉编码器，848 M 参数。
本项目用**纯文本提示**：每类一次（可多近义词），出来的实例合并到同一统一类别：

| 统一类别 | 文本提示 |
|---|---|
| truck | `truck` |
| train | `train` |
| boat | `ship` |
| machinery | `excavator` / `bulldozer` / `forklift` / `tractor` |
| storage tank | `storage tank` / `fuel tank` |

因为依赖与本项目 venv 不同（官方要求 py ≥ 3.12、torch ≥ 2.7、CUDA ≥ 12.6），
推理放在独立环境 `a_model_down/sam3/.venv`，由适配器以子进程调用，产物格式与其他方案完全一致。

## 实测（industrial20，20 图 / 62 实例）

| box AP | box AP50 | mask AP | mask AP50 | mask AP（COCO 3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| **0.574** | **0.647** | **0.548** | **0.647** | 0.439 | 0.942 | 4.69 GB |

- 逐类 mask AP：truck 0.699 / train 0.617 / **boat 0.000** / machinery 0.564 / storage tank 0.858。
- 原始指标：[results/metrics.json](results/metrics.json)。

## 优点 / 局限

**优点**：唯一能覆盖工业专有类的方案，且这两类上 AP 很高（0.564 / 0.858）；框与掩模同时领先。

**局限**：
- **速度**：每张图对每个提示各前向一次；7 个提示 → 0.94 s（YOLOv8s 的 **127×**）。
- **显存**：4.69 GB（YOLO 的 20×），3090 上无法与其它服务共存。
- **`ship` 提示在本数据 boat 类上 0 分**：唯一 1 个 GT 实例是近景货船，`ship` 提示未召回 → 说明提示词选择对结果影响很大。
- 加载 5.1 s（含权重读取与首次前向）。

## 适用场景

类别不固定、需要「一句话就检」的巡检 / 盘点场景；离线批处理或显存充足的服务端。

## 复现

```bash
# SAM 3 独立环境（脚本需自备，见 docs/overview.md）
cd "${SOTA_REAL_DET_SEG_A_MODEL_DOWN:-../a_model_down}/sam3" && ./setup_env.sh && ./download.sh
cd -                                                        # 回到仓库根目录
PYTHONPATH=src .venv/bin/python -m sota_real_det_seg.cli.main eval --methods sam3_1
```

## 已知问题

- Hugging Face 的 `facebook/sam3*` 是**门控仓库**（需申请 + token），本项目统一走 ModelScope 镜像下载。
- 用 `sam3.1_multiplex.pt` 加载到 image model 会缺 4 个 `inst_interactivity` 卷积权重
  （`convs.3.conv_1x1/conv_3x3`），因为本项目不做交互式点选；不影响文本提示检测。
- 低分阈值：写盘阈值 0.05；SAM 3 每张会返回 200 个候选（含大量低分），报告图只叠加 score ≥ 0.3。

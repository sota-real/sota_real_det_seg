# sota_real_det_seg — 检测 / 实例分割：YOLOv8 vs SAM 3.1 vs RF-DETR-Seg（2026-12-09）

> `sota_real` 系列 · **目标检测与实例分割** 方向。
> 项目概况（任务定义 / 数据来源 / 评测口径 / 复现）见 [docs/overview.md](docs/overview.md)；
> 维护流程、评测契约与交付 checklist 见 [AGENTS.md](AGENTS.md)；输入输出契约见 [docs/io_contract.md](docs/io_contract.md)。

> **一句话**：在 20 张重工业 / 工程机械图（[industrial20](#1-数据)）上，**开放词表的 SAM 3.1 掩模 AP 最高（0.548）**，
> 因为它能检到工程机械与储罐；但**只看 COCO 同名类（truck / train / boat）时 RF-DETR-Seg-2XL 最强（mask AP 0.681）**，
> 且速度快 **20 倍**（0.047 s vs 0.94 s/张）。闭集模型在 machinery / storage tank 两类上必然 0 分。
>
> 全部数字来自本机同一套 20 张数据、同一套 pycocotools 指标（RTX 3090），不引用论文指标。

![四方案掩模对比](docs/figures/montage_compare.jpg)

*图：GT 框（第一行）与四个方案的掩模叠加（score ≥ 0.3）。第 1 列拖拉机平板运输（machinery），
第 2 列集装箱平车 + 卧式罐体（train + storage tank），第 3 列重卡（truck）。
SAM 3.1 行能把拖拉机检成 machinery（橙色）、罐体检成 storage tank（品红），闭集模型这两类完全没有输出。*

## 0 当前最优（按维度）

| 维度 | 最优 | 次优 | 取舍 |
|---|---|---|---|
| 掩模精度（全部 5 类） | **SAM 3.1** mask AP **0.548** / AP50 0.647 | RF-DETR-Seg-2XL 0.408 / 0.511 | 要检工业专有类只能选开放词表 |
| 掩模精度（COCO 同名 3 类） | **RF-DETR-Seg-2XL** mask AP **0.681** / AP50 0.851 | YOLOv8s-seg 0.517 / 0.785 | 类在词表里就别用 SAM 3 |
| 框精度 | **SAM 3.1** box AP 0.574 / AP50 0.647 | RF-DETR-Seg-2XL 0.427 / 0.503 | 同上，按词表覆盖选择 |
| 速度（单张，RTX 3090） | **YOLOv8s-seg 7.4 ms** | YOLO26s-seg 8.0 ms；RF-DETR-2XL 46.5 ms | 产线实时优先 YOLO |
| 显存 | **YOLO 系 0.23 GB** | RF-DETR-2XL 0.39 GB；SAM 3.1 **4.69 GB** | 边缘设备只能 YOLO |
| 工业专有类（machinery / storage tank） | **仅 SAM 3.1**（AP 0.564 / 0.858） | 其余全部 0 | 闭集模型词表缺口，不是调参问题 |

> 逐类支撑数与指标见 [docs/metrics/raw/summary.json](docs/metrics/raw/summary.json)；
> 单方案细节见 [docs/methods/](docs/methods/)；未进榜 / 未实测方案见 [docs/appendix/](docs/appendix/)。

## 1 数据

固定评测集 `data/processed/industrial20`：**20 张重工业 / 工程机械 / 货运场景**，
标注取自 **LVIS val**（图片是 COCO 公开图片，掩模来自 LVIS 多边形标注），人工逐张目检挑选。

| 统一类别 | 来源 LVIS 类 | GT 实例数 | 是否在 COCO 词表 |
|---|---|---:|---|
| truck | truck / pickup_truck / trailer_truck / tow_truck / garbage_truck | 16 | 是 |
| train | train_(railroad_vehicle) / bullet_train | 31 | 是 |
| boat | boat / cargo_ship | 1 | 是 |
| machinery | forklift / bulldozer / power_shovel / tractor | 11 | **否** |
| storage tank | tank_(storage_vessel) | 3 | **否** |

- 图片与标注来源、SHA256、许可见 [data/raw/SOURCES.json](data/raw/SOURCES.json)；构建脚本 [scripts/build_dataset.py](scripts/build_dataset.py)。
- 目检预览：[docs/figures/data_industrial20.jpg](docs/figures/data_industrial20.jpg)。
- **已知局限**：20 张、5 类、62 个实例，boat 只有 1 个实例 → 单类 AP 方差大；
  公开数据里没有「钢板表面缺陷」的实例分割标注（NEU-Seg 只有缺陷掩模、无 COCO 类），
  该方向单列在 [docs/appendix/](docs/appendix/README.md) 说明为何不并入本榜。

## 2 结果（本机实测，20 张 / 62 实例）

| 方案 | box AP | box AP50 | mask AP | mask AP50 | mask AP（COCO 3 类） | s/张 | 显存 GB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **SAM 3.1** | **0.574** | **0.647** | **0.548** | **0.647** | 0.439 | 0.942 | 4.69 |
| **RF-DETR-Seg-2XL** | 0.427 | 0.503 | 0.408 | 0.511 | **0.681** | 0.047 | 0.39 |
| YOLOv8s-seg | 0.419 | 0.491 | 0.310 | 0.471 | 0.517 | **0.0074** | **0.23** |
| YOLO26s-seg | 0.369 | 0.471 | 0.283 | 0.456 | 0.472 | 0.0080 | 0.23 |

逐类 mask AP：

| 方案 | truck | train | boat | machinery | storage tank |
|---|---:|---:|---:|---:|---:|
| SAM 3.1 | **0.699** | **0.617** | 0.000 | **0.564** | **0.858** |
| RF-DETR-Seg-2XL | 0.617 | 0.524 | **0.900** | 0 | 0 |
| YOLOv8s-seg | 0.548 | 0.404 | 0.600 | 0 | 0 |
| YOLO26s-seg | 0.535 | 0.382 | 0.500 | 0 | 0 |

![指标柱状图](docs/figures/compare_metrics.png)

### 2.1 结论

1. **「识别」和「掩模识别」的差距是一致的**：四个方案的 mask AP 都比 box AP 低 0.11–0.13，
   说明掩模质量是共性瓶颈，不是某个模型的问题。
2. **开放词表 vs 闭集是决定性差异**：machinery（11 个实例）与 storage tank（3 个）上，
   YOLO / RF-DETR 结构上不可能输出 → 0；SAM 3.1 用
   `excavator / bulldozer / forklift / tractor` 与 `storage tank / fuel tank` 多提示合并后拿到 0.564 / 0.858。
3. **只比词表内类别时，闭集模型反超**：mask AP 0.681（RF-DETR）> 0.517（YOLOv8s）> 0.439（SAM 3.1）。
   也就是「SAM 3 精度更高」只在**类目覆盖范围**上成立，不是在「已知类别的分割质量」上成立。
4. **速度差 2 个数量级**：YOLOv8s 7.4 ms vs SAM 3.1 942 ms（单张，7 个文本提示）。
   SAM 3.1 每张图要对每个提示各前向一次，提示数直接乘在时间上。
5. **YOLO26s 在本数据上略低于 YOLOv8s**（mask AP 0.283 vs 0.310）：20 张样本量下差异不显著，
   不作为「YOLO26 更差」的结论，只说明在小样本工业场景上不能默认新版本更好。

> 判定规则（AGENTS.md §6）：新方案要「更好」需在某一维度显著领先（精度 +20% 或速度快 2×）且其他维度不回退 >10%。
> 因此本榜按用途分档，而不是给一个总分：**开放词表 / 工业专有类 → SAM 3.1；COCO 已知类 + 实时 → RF-DETR-Seg-2XL；极限速度 → YOLOv8s-seg**。

## 3 复现

```bash
# 在仓库根目录
uv sync --extra dev                                   # torch 2.15 + ultralytics + rfdetr + pycocotools

# 权重（YOLO 走 ultralytics 自动下载；默认目录与 paths.py 一致，可用环境变量覆盖）
scripts/download_weights.sh all
export SOTA_REAL_DET_SEG_WEIGHTS=${SOTA_REAL_DET_SEG_WEIGHTS:-$(cd .. && pwd)/seg_models}

# 评测数据 industrial20 已随仓库提供；仅在需要重建数据集时执行：
# python scripts/build_dataset.py select && python scripts/build_dataset.py build

# SAM 3.1 走独立环境（官方要求 torch ≥ 2.7 / py3.12，与本项目 venv 隔离；脚本需自备）
#   权重：ModelScope facebook/sam3 -> $SOTA_REAL_DET_SEG_WEIGHTS/sam3.1/sam3.1_multiplex.pt
#   环境：$SOTA_REAL_DET_SEG_A_MODEL_DOWN/sam3/{setup_env.sh,download.sh,predict_coco.py}

PYTHONPATH=src .venv/bin/python -m sota_real_det_seg.cli.main eval     # 跑全部 4 个方案
python scripts/render_figures.py && python scripts/make_figures.py
```

LVIS 标注（200 MB，不入库）：

```bash
mkdir -p data/raw/lvis && cd data/raw/lvis
curl -LO https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip && unzip lvis_v1_val.json.zip
```

## 4 变更记录

| 日期 | 变更 |
|---|---|
| 2026-12-09 | 建立项目：industrial20 数据集（LVIS val 目检 20 张）、四个方案评测、图与文档 |
| 2026-12-09 | SAM 3.1 改用 ModelScope 的 `sam3.1_multiplex.pt`（HF `facebook/sam3` 为门控仓库，需申请 + token） |

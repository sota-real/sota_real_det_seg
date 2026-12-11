# AGENTS.md — 维护手册（给下一次接手这个项目的 AI）

> **系列**：`sota_real` 系列的 **检测 / 实例分割** 方向。
>
> **这个项目是什么**：`sota_real_det_seg` 是「**检测 + 实例掩模**」的长期实验台。不绑定任何模型，
> 目标是持续找到并维护「**当前时间点各维度最优**」的方案：精度、速度、显存、类目覆盖、许可。
>
> **你的任务**：找到可能更好的方案 → 在同一套 `industrial20` 数据与同一套 pycocotools 指标下实测 →
> 更新根 README 榜单与单方案报告。不做「论文数字搬运」，不写「未验证的更好」。

---

## 1 铁律

1. **所有数字必须来自本机同数据运行**（`data/processed/industrial20`），不引用论文 / 博客指标。
2. **跑不通就写「未实测」**，写清卡在哪（权重门控 / 依赖冲突 / 显存 / 许可），不允许编造或用别的数据代替。
3. **计时口径写清楚**：本项目统一 **单张推理中位数（预热后，不含权重加载）**；
   多提示模型（SAM 3）必须注明含几个提示。端到端服务不得与纯 forward 横比。
4. **比较前先对齐**：所有方案先写 `outputs/<method>/pred_coco.json`（COCO results），再进 `metrics/coco.py`。
5. **闭集 vs 开放词表必须分开说**：YOLO / RF-DETR 只认 COCO 80 类，`machinery` / `storage tank` 为 0 是
   **词表缺口**，不要写成「模型更差」；反之 SAM 3 在 `mask_ap_coco3` 上落后也要照实写。
6. **数据合规**：只用公开可下载数据；`data/raw/SOURCES.json` 必须记录 URL、字节数、SHA256、许可。
7. **不破坏已验证结论**：改代码后跑 `pytest tests -q` 与 `report`，历史数字未变才提交；旧结论只修链接。

---

## 2 项目地图

| 路径 | 职责 |
|---|---|
| `README.md` | **汇总报告**：结论、按维度榜单、带图对比 |
| `docs/overview.md` | 项目概况：目标 / 任务定义 / 数据 / 评测口径 / 复现 |
| `docs/io_contract.md` | 输入 / 输出 / 坐标 / 指标字段契约 |
| `docs/methods/<name>/` | 每个方案：`README.md` + `paper/` + `results/` + `data/` |
| `docs/appendix/` | 未进榜 / 未实测（含「钢板缺陷为什么没并入」） |
| `docs/upstream/` | 上游 README / 权重 / 许可 |
| `docs/figures/` | `data_*` / `montage_*` / `compare_*`，`INDEX.md` 由脚本生成 |
| `docs/metrics/raw/summary.json` | 跨方案汇总指标（证据） |
| `src/sota_real_det_seg/paths.py` | 统一路径（含 sota 系列权重根 `seg_models`） |
| `src/sota_real_det_seg/types.py` | `MethodResult`：所有方案的统一出口 |
| `src/sota_real_det_seg/metrics/coco.py` | 唯一的指标实现（COCOeval + 逐类 + coco3 子集） |
| `src/sota_real_det_seg/methods/` | `yolo.py` / `rfdetr_seg.py` / `sam3.py` + `common.py`（类别映射、提示词） |
| `scripts/build_dataset.py` | `select`（挑图 + 下载 + 写 SOURCES.json）/ `build`（生成 processed） |
| `scripts/render_figures.py` | 数据预览 / 方案对比 / 指标柱状图 |
| `scripts/make_figures.py` | 图件索引 + 链接自检 |
| `data/` `outputs/` `weights/` | 数据 / 运行产物 / 权重（后两者不入库） |

---

## 3 五步工作流

### 第 1 步：数据

1. 只在 `industrial20` 上评测（20 张、5 类、62 实例）；**扩展数据必须另建 `data/processed/<new>` 并单独写指标**，
   不得改写旧集数字；
2. 新样本来源写 `data/raw/SOURCES.json`（URL / bytes / SHA256 / license），跑 `python scripts/fetch_data.py --check`；
3. 类别映射统一在 `methods/common.py`，不要在适配器里各写一份。

### 第 2 步：方案

1. 新建 `src/sota_real_det_seg/methods/<name>.py`，`run(...)` 必须写 `pred_coco.json` + `timings.json`；
2. `bbox` 绝对像素、`segmentation` 为原图尺寸 RLE（见 io_contract §1）；
3. 在 `cli/main.py::METHODS` 注册（名字 = 产物目录名 = 文档目录名）。

### 第 3 步：指标

1. 只准用 `metrics/coco.py::evaluate`，不要自己写 AP；
2. `cli eval` 会写 `outputs/<m>/metrics.json` 并归档到 `docs/methods/<m>/results/metrics.json`；
3. `cli report` 生成 `docs/metrics/raw/summary.json`。

### 第 4 步：图

1. `python scripts/render_figures.py` 生成数据预览 / 对比图 / 柱状图；
2. 图里方案顺序固定为 `SAM 3.1 → RF-DETR-Seg-2XL → YOLOv8s → YOLO26s`（与 README 榜单一致）；
3. `python scripts/make_figures.py` 检查断链。

### 第 5 步：报告

1. 根 `README.md`：结论、按维度榜单、数据、结果表、带图对比、复现、变更记录；
2. 每个方案 `docs/methods/<name>/README.md`：定位 / 输入输出 / 实测 / 优缺点 / 适用 / 复现 / 已知问题；
3. 更新 `docs/README.md` 索引与根 README 的 §变更记录。

---

## 4 命名契约

- 指标：`snake_case` + 单位后缀（`mask_ap`、`inference_s_per_image`、`vram_peak_gb`）；
- 方案名：小写下划线，与权重文件名对应（`yolov8s_seg` ↔ `yolov8s-seg.pt`）；
- 图：`data_<dataset>.jpg`、`montage_<variant>.jpg`、`compare_<variant>.png`。

---

## 5 接入新方案 checklist

- [ ] 读官方 README / 论文，确认输入、输出、许可、权重来源（门控仓库要先确认能否拿到权重）；
- [ ] 写适配器，注册到 `METHODS`；
- [ ] `cli eval --methods <name>` 跑全量，检查 `pred_coco.json` 的 `image_id` / `category_id` 映射正确
      （**重点检查类名映射错位**：RF-DETR 的 class_id 是 1-based）；
- [ ] 建 `docs/methods/<name>/` 四件套；
- [ ] 更新根 README 榜单（进前二才进榜，其余进 `docs/appendix/`）；
- [ ] `pytest tests -q` 全绿、`report` 正常、`make_figures.py` 无断链。

---

## 6 评测契约（判定「更好」的唯一标准）

| 维度 | 指标 | 备注 |
|---|---|---|
| 精度 | `mask_ap`（主）+ `mask_ap50`（次） | 同时报 `box_ap` 与 `mask_ap_coco3` |
| 速度 | `inference_s_per_image` | 单张中位数；多提示模型注明提示数 |
| 资源 | `vram_peak_gb` + `load_s` | 服务方案必须报 |
| 覆盖 | 能输出哪些统一类别 | 闭集模型必须写词表缺口 |
| 失败模式 | 具体样本 id + 现象 | 写进 `results/README.md` |
| 许可 | 代码 + 权重 | AGPL / 非商用必须标 |

**判定规则**：新方案要「更好」需满足

1. 至少一个维度显著优势（`mask_ap` 相对提升 ≥ 20%，或速度快 ≥ 2×，或覆盖了此前不支持的类别）；
2. 其他维度不回退 > 10%；
3. 在全部固定样本上成立（不能只在 3 张最容易的图上成立）。

不满足的方案只能写进 `docs/appendix/` 的「特定场景备选」。

---

## 7 常见坑

| 坑 | 说明 |
|---|---|
| 类别映射错位 | RF-DETR `class_id` 是 1-based COCO id，`class_names` 是 0-based 列表；错了 AP 会掉到 0.02 |
| 掩模尺寸不一致 | RLE 的 `size` 必须是原图 (h,w)，否则 COCOeval 直接报错 / 记 0 |
| 只报整体 AP | 必须同时报 `mask_ap_coco3`，否则闭集模型被系统性低估 |
| 低分不截断 | 置信度阈值 0.001 会产生近 2000 个候选，AP 不受影响但耗时/落盘变大 |
| 提示词影响巨大 | SAM 3 用 `ship` 检 boat 得 0 分；换提示词要重跑并在文档里记一行 |
| 显存冲突 | SAM 3 需 4.7 GB；本机有 vLLM 常驻时先把 `unlimited-svg` 停掉再跑 |
| 篡改历史 | `data/raw/`、`docs/metrics/raw/` 的历史证据不覆盖，替换要在 README 变更记录写一行 |

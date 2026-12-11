# 附录：未进主榜 / 未实测方案

主榜只保留按用途的前两名；以下方案保留结论与原因，不进主榜。

| 方案 / 方向 | 环节 | 本机结论 | 未进主榜的原因 | 说明 |
|---|---|---|---|---|
| YOLOv8m-seg / YOLO11s-seg / YOLO26m-seg | 检测 + 掩模 | 未实测 | 本地有权重，但 20 张数据上 s 尺寸已足够对比，m 尺寸结论预计一致 | 权重在 `seg_models/`，可直接用 `eval --methods` 扩展 |
| SAM 3 的 box / point 提示模式 | 掩模 | 未实测 | 本项目只评「文本提示」，交互式提示不是自动化评测口径 | 权重已含 inst_interactivity 结构，但 multiplex ckpt 缺 4 个 conv |
| RF-DETR-Seg-L / XL | 检测 + 掩模 | 未实测 | 2XL 已是同族最强，L/XL 只会更弱 | 切换 `methods/rfdetr_seg.py::size` 即可 |
| **钢板表面缺陷（NEU-Seg / Severstal）** | 缺陷分割 | **不并入本榜** | 见下 | — |

## 为什么钢板缺陷没有并入主榜

1. **类别体系不同**：NEU-Seg 是「裂纹 / 划痕 / 麻点」这类**缺陷掩模**（200×200 灰度小图，逐像素标注），
   没有 `truck / train / machinery` 这类**物体实例**概念；与本榜的 5 类实例分割不可比。
2. **闭集模型必然 0 分**：COCO 80 类里没有任何缺陷类，YOLO / RF-DETR 在该任务上无法输出，
   榜单会退化成「SAM 3 得 1 分、其余 0 分」，没有信息量。
3. **公开性**：Severstal 需 Kaggle 账号与竞赛条款；NEU-Seg 的官方镜像（GitHub `donghongwen/NEU_Seg`）
   可下载但无统一许可声明。真要评，应单独立项（`sota_real_steel_defect`），用缺陷专用指标（Dice / IoU / PRO），
   而不是复用 COCO AP。

## 重新进主榜的条件

1. 在 `industrial20` 全部 20 张上有完整实测；
2. 至少一个维度进入该环节前两名，且其他维度不回退 > 10%；
3. 原始指标 JSON 已归档到 `docs/methods/<name>/results/`。

判定口径见 [../../AGENTS.md](../../AGENTS.md) §6。

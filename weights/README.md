# 权重

本目录默认不入库。本项目实际权重统一放在 sota 系列的类别目录：

| 方案 | 权重路径 |
|---|---|
| YOLOv8s-seg | `/home/hrzn/D/models/seg_models/yolov8s-seg.pt` |
| YOLO26s-seg | `/home/hrzn/D/models/seg_models/yolo26s-seg.pt` |
| SAM 3.1 | `/home/hrzn/D/models/seg_models/sam3.1/sam3.1_multiplex.pt` |
| RF-DETR-Seg-2XL | `~/.cache/roboflow/models/rf-detr-seg-xxlarge.pt`（包自动下载） |

路径可用环境变量覆盖：`SOTA_REAL_DET_SEG_WEIGHTS`（默认 `<models>/seg_models`）。
YOLO 权重可用 `scripts/download_weights.sh all` 自动下载；SAM 3.1 需独立环境（见 README §3）。
来源与许可见 [docs/upstream/README.md](../docs/upstream/README.md)。

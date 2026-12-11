# 上游资料与链接

集中记录各方案的上游仓库、权重与许可，便于离线查阅与合规检查。

| 项目 | 上游仓库 | 权重位置 | 许可 |
|---|---|---|---|
| YOLOv8-seg | <https://github.com/ultralytics/ultralytics> | `seg_models/yolov8s-seg.pt` | **AGPL-3.0**（商用需授权） |
| YOLO26-seg | <https://docs.ultralytics.com/models/yolo26/> · arXiv 2606.03748 | `seg_models/yolo26s-seg.pt` | **AGPL-3.0**（商用需授权） |
| RF-DETR-Seg | <https://github.com/roboflow/rf-detr> · arXiv 2511.09554 | `~/.cache/roboflow/models/rf-detr-seg-xxlarge.pt` | Apache-2.0 |
| SAM 3.1 | <https://github.com/facebookresearch/sam3> · arXiv 2511.16719 | `seg_models/sam3.1/sam3.1_multiplex.pt` | SAM License（研究可用） |
| LVIS 标注 | <https://www.lvisdataset.org/> | `data/raw/lvis/lvis_v1_val.json`（不入库） | CC BY 4.0 |
| COCO 图片 | <https://cocodataset.org/> | `data/raw/images/`（不入库） | Flickr 原图许可 |

## 规则

1. 官方 README 若复制进来，必须逐字并注明来源与日期；
2. 权重只记录来源与许可，不提交（`weights/` 已忽略）；
3. 商用限制（AGPL / SAM License）必须在根 README §9 与方案 `paper/README.md` 同时写明。

输入 / 输出统一口径见 [../io_contract.md](../io_contract.md)。

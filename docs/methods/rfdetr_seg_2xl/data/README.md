# 数据与产物

| 类型 | 路径 |
|---|---|
| 输入 | `data/processed/industrial20/images/` + `annotations.json` |
| 预测 | `outputs/rfdetr_seg_2xl/pred_coco.json` |
| 计时 | `outputs/rfdetr_seg_2xl/timings.json` |
| 归档指标 | `docs/methods/rfdetr_seg_2xl/results/metrics.json` |

权重不落在本项目 `weights/`，由 `rfdetr` 包按模型尺寸自动缓存到 `~/.cache/roboflow/models/`。

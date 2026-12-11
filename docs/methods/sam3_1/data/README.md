# 数据与产物

| 类型 | 路径 |
|---|---|
| 输入 | `data/processed/industrial20/images/` + `annotations.json` |
| 推理环境 | `/home/hrzn/D/models/a_model_down/sam3/.venv`（独立 torch 2.15 + sam3） |
| 推理脚本 | `/home/hrzn/D/models/a_model_down/sam3/predict_coco.py` |
| 预测 | `outputs/sam3_1/pred_coco.json` |
| 提示词 | `outputs/sam3_1/prompts.json` |
| 计时 | `outputs/sam3_1/timings.json` |
| 归档指标 | `docs/methods/sam3_1/results/metrics.json` |

SAM 3 不在本项目 venv 里安装，避免与 Ultralytics / rfdetr 的 torch 版本约束互相冲突。

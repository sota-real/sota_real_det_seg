# SAM 3.1 · 实测结果

| box AP | box AP50 | mask AP | mask AP50 | mask AP（3 类） | s/张 | 显存 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.574 | 0.647 | **0.548** | 0.647 | 0.439 | 0.942 | 4.69 GB |

- 原始指标：`metrics.json`（由 `outputs/sam3_1/metrics.json` 归档）。
- 计时口径：`set_image` + 7 个 `set_text_prompt`，CUDA 同步，预热 1 张后中位数；不含 5.1 s 权重加载。
- 文本提示：见 [prompts.json](../../../../outputs/sam3_1/prompts.json)。

## 失败样本

| 样本 | 现象 | 原因 |
|---|---|---|
| boat（唯一 1 个 GT） | AP = 0 | 提示 `ship` 未召回近景货船；换 `boat` 提示应可召 |
| 000000419882（编组场逆光） | train 掩模碎片化 | 强逆光 + 长条车厢 |
| 000000471136（室内罐体） | storage tank 误检多 | 罐体被遮挡，提示 `fuel tank` 也响应热水器 |

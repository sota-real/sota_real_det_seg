# 跨方案汇总指标

这里放**机器可读**的跨方案汇总，由 `sota-real-det-seg report` 生成：

```
docs/metrics/raw/summary.json
```

## 结构

```json
{
  "version": "0.1.0",
  "methods": {
    "<method>": {
      "method": "<method>",
      "dataset": "industrial20",
      "metrics": {"mask_ap": 0.0, "mask_ap50": 0.0, "mask_ap_coco3": 0.0, "inference_s_per_image": 0.0},
      "artifacts": {"pred_coco.json": "outputs/<method>/pred_coco.json"},
      "notes": "计时口径 / 词表缺口 / 许可"
    }
  },
  "dataset": {"name": "industrial20", "instances": {"truck": 16, "...": 0}, "num_images": 20}
}
```

## 规则

- 方案专属指标归档在 `docs/methods/<method>/results/metrics.json`，不要只留汇总；
- 历史证据不要覆盖；重跑后到根 README §变更记录 写一行；
- 没有本机实测的方案不写数字，只写「未实测」。

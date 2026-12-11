# 运行产物

每个方案一个目录：

```
outputs/<method>/
├── metrics.json     # 指标（键名见 docs/io_contract.md §5）
├── <artifact>       # 点云 / SVG / 网格 / 预测图等
└── ...
```

- 本目录默认不入库（见 `.gitignore`）；
- 报告引用的证据请归档到 `docs/methods/<method>/results/` 与 `docs/figures/`；
- 不要把中间过程图放进 `docs/`。

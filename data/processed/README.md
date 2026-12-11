# 统一格式数据

由 `python scripts/build_dataset.py build` 从 `data/raw/` 生成。

```
data/processed/industrial20/
├── images/               # 20 张原图，文件名 = LVIS/COCO image id
├── annotations.json      # COCO 格式，5 类统一类别，掩模为多边形
└── MANIFEST.json         # 逐图 sha256 / 尺寸 + 逐类实例数
```

- 标注来源 LVIS val（多边形），面积 < 2500 px² 的实例剔除；
- 类别映射见 `scripts/build_dataset.py::CATEGORY_MAP` 与 [docs/io_contract.md](../docs/io_contract.md) §4；
- 不要手工修改本目录；改选择集请改 `CURATED_IDS` 后重跑 `select` + `build`。

# 共享汇总图

README 与 `docs/overview.md` 引用的图都放这里；`INDEX.md` 由 `python scripts/make_figures.py` 生成。

## 命名约定

| 前缀 | 用途 | 示例 |
|---|---|---|
| `data_<id>.png` | 单个数据样本预览 | `data_sample_a.png` |
| `compare_<id>_<variant>.png` | 同一样本、多方案对比 | `compare_sample_a_white.png` |
| `montage_<variant>.png` | 多样本拼图 | `montage_white.png` |
| `<stage>_<...>.png` | 按环节分目录（可选） | `cloud/...`、`surface/...` |

## 规则

1. 图的方案顺序、配色在各图间保持一致（与 README 榜单顺序一致）；
2. 图注写清「左边是什么、每个面板是什么」，不要只写文件名；
3. 移动 / 重命名图后跑 `python scripts/make_figures.py`，确认 README 没有断链；
4. 中间过程图不要放这里，放 `outputs/`。

# 原始数据

只放**公开可下载**的数据，并附带 `SOURCES.json` 记录来源、大小、校验与许可。

```
data/raw/
├── SOURCES.json          # 20 张图（url / path / bytes / sha256 / license）+ 标注来源
├── images/               # 20 张 COCO 原图（不入库）
└── lvis/lvis_v1_val.json # LVIS val 标注 200 MB（不入库，手动下载）
```

## SOURCES.json 结构

```json
{
  "dataset": "industrial20",
  "annotation": {"id": "lvis_v1_val", "url": "...", "path": "raw/lvis/lvis_v1_val.json", "license": "CC BY 4.0"},
  "selection": "人工挑选并目检的 20 张重工业场景",
  "items": [
    {"id": "lvis_219544", "url": "http://images.cocodataset.org/train2017/000000219544.jpg",
     "path": "raw/images/000000219544.jpg", "bytes": 0, "sha256": "...", "license": "COCO 图片（LVIS 标注）",
     "width": 640, "height": 480}
  ]
}
```

## 下载与校验

```bash
# LVIS 标注（200 MB）
mkdir -p data/raw/lvis && cd data/raw/lvis
curl -LO https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip && unzip lvis_v1_val.json.zip
cd ../../..

python scripts/build_dataset.py select    # 按 CURATED_IDS 下载 20 张图并写 SOURCES.json
python scripts/fetch_data.py --check      # 校验 sha256
python scripts/build_dataset.py build     # 生成 data/processed/industrial20
```

公开但不可再分发的数据在 `license` 里写明，并加入 `.gitignore`（本目录默认整目录忽略，只保留本文件与 `SOURCES.json`）。

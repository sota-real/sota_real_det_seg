"""构建固定评测集：20 张重工业 / 工程机械场景（LVIS val 标注 → 统一 COCO 格式）。

两步：

    python scripts/build_dataset.py select   # 从 LVIS val 分池挑选 20 张，下载并写 SOURCES.json
    python scripts/build_dataset.py build    # 生成 processed/industrial20（图片 + annotations.json + MANIFEST）

为什么用 LVIS val：COCO 只有 truck/train/boat 这类通用类，没有任何工程机械 / 工业设施类；
LVIS 在同一批 COCO 图片上标注了 forklift、bulldozer、power_shovel、tractor、storage tank 等，
可以支撑「重工业场景」的实例 / 掩模评测。图片是 COCO 公开图片，许可与 COCO 一致。

选图分池（保证覆盖，而不是按单一分数排序）：
    machinery ≤ 8 张（叉车 / 推土机 / 挖掘机 / 拖拉机）
    storage tank ≤ 5 张（储罐、罐车罐体，最接近「钢板罐体 / 压力容器」的重工业场景）
    train ≤ 4 张（干线货运列车）
    truck ≤ 8 张（重卡 / 半挂 / 垃圾车，补齐到 20 张）
"""

from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
from collections import Counter
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET = "industrial20"
TARGET_N = 20
MIN_AREA = 2500  # 太小实例（<约 50×50 像素）不参与评测，避免标注噪声

# LVIS 原始类名 → 统一类别（id 固定，写进 docs/io_contract.md）
CATEGORY_MAP: dict[str, int] = {
    "truck": 1, "pickup_truck": 1, "trailer_truck": 1, "tow_truck": 1, "garbage_truck": 1,
    "train_(railroad_vehicle)": 2, "bullet_train": 2,
    "cargo_ship": 3, "boat": 3,
    "forklift": 4, "bulldozer": 4, "power_shovel": 4, "tractor_(farm_equipment)": 4,
    "tank_(storage_vessel)": 5,
}
CATEGORY_NAMES = {1: "truck", 2: "train", 3: "boat", 4: "machinery", 5: "storage tank"}
# 与 COCO 预训练词表同名的类别（闭集模型能检）；machinery / storage tank 只有开放词表模型才可能检到
COCO_OVERLAP = {1, 2, 3}

# 人工挑选并逐张目检过的 20 张（LVIS val image id）。
# 先用「工程机械 / 储罐 / 干线列车 / 重卡」分池打分生成候选，再剔掉街景、市场、宠物等误标图。
# 组成：工程机械 6、储罐 3、货运列车 7、重卡 3、仓库物流 1。
CURATED_IDS: list[int] = [
    # machinery：工地自卸车 / 挖掘机平板运输 / 拖拉机平板 / 自卸车 / 拖拉机 / 老式机械
    219544, 20182, 155505, 52609, 417334, 229948,
    # storage tank：卧式罐体、厂区储罐、储罐运输
    356298, 361477, 396338,
    # train：货运机车、集装箱平车、编组场
    137727, 419882, 439589, 180982, 30418, 529857, 376802,
    # truck + 仓库物流
    465675, 167166, 29761, 471136,
]


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def lvis() -> dict:
    path = ROOT / "data" / "raw" / "lvis" / "lvis_v1_val.json"
    if not path.is_file():
        raise SystemExit(
            f"缺少 {path}。先下载：\n"
            "  mkdir -p data/raw/lvis && cd data/raw/lvis\n"
            "  curl -LO https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip && unzip lvis_v1_val.json.zip"
        )
    return json.loads(path.read_text(encoding="utf-8"))


def usable_annotations(data: dict) -> list[dict]:
    """过滤：统一类别内、非 crowd、面积达标。"""
    cats = {c["id"]: c["name"] for c in data["categories"]}
    out = []
    for ann in data["annotations"]:
        name = cats.get(ann["category_id"])
        if name not in CATEGORY_MAP or ann.get("iscrowd"):
            continue
        if ann.get("area", 0) < MIN_AREA:
            continue
        out.append({**ann, "unified": CATEGORY_MAP[name]})
    return out


def select() -> int:
    data = lvis()
    images = {im["id"]: im for im in data["images"]}
    picked = CURATED_IDS
    missing = [iid for iid in picked if iid not in images]
    if missing:
        raise SystemExit(f"LVIS val 里找不到这些 image id：{missing}")

    raw_dir = ROOT / "data" / "raw" / "images"
    raw_dir.mkdir(parents=True, exist_ok=True)
    items = []
    for image_id in picked:
        im = images[image_id]
        url = im["coco_url"]
        name = url.rsplit("/", 1)[-1]
        target = raw_dir / name
        if not target.is_file():
            print(f"GET {url}")
            urllib.request.urlretrieve(url, target)
        items.append({
            "id": f"lvis_{image_id}",
            "url": url,
            "path": f"raw/images/{name}",
            "bytes": target.stat().st_size,
            "sha256": sha256_of(target),
            "license": "COCO 图片（LVIS 标注，CC BY 4.0 标注 / Flickr 原图许可）",
            "width": im["width"],
            "height": im["height"],
        })

    sources = {
        "dataset": DATASET,
        "annotation": {
            "id": "lvis_v1_val",
            "url": "https://dl.fbaipublicfiles.com/LVIS/lvis_v1_val.json.zip",
            "path": "raw/lvis/lvis_v1_val.json",
            "license": "LVIS v1.0 标注，CC BY 4.0（非商用需遵守 LVIS 条款）",
        },
        "selection": f"人工挑选并目检的 {TARGET_N} 张重工业场景（候选来自 LVIS val 工业类实例面积 ≥ {MIN_AREA}px 的打分池）",
        "items": items,
    }
    (ROOT / "data" / "raw" / "SOURCES.json").write_text(
        json.dumps(sources, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    counts = Counter()
    keep = set(picked)
    for ann in usable_annotations(data):
        if ann["image_id"] in keep:
            counts[CATEGORY_NAMES[ann["unified"]]] += 1
    print(f"picked {len(picked)} images; instances: {dict(counts)}")
    return 0


def build() -> int:
    data = lvis()
    images = {im["id"]: im for im in data["images"]}
    sources = json.loads((ROOT / "data" / "raw" / "SOURCES.json").read_text(encoding="utf-8"))
    wanted = {int(item["id"].split("_")[-1]): item["path"].rsplit("/", 1)[-1] for item in sources["items"]}
    anns = usable_annotations(data)

    out = ROOT / "data" / "processed" / DATASET
    img_out = out / "images"
    if img_out.is_dir():  # 重建时清掉上一轮选中的图，避免新旧混杂
        for stale in img_out.iterdir():
            if stale.name not in set(wanted.values()):
                stale.unlink()
    img_out.mkdir(parents=True, exist_ok=True)

    coco_images, manifest = [], []
    for image_id, name in sorted(wanted.items()):
        src = ROOT / "data" / "raw" / "images" / name
        dst = img_out / name
        if not dst.is_file() or dst.stat().st_size != src.stat().st_size:
            dst.write_bytes(src.read_bytes())
        im = images[image_id]
        coco_images.append({"id": image_id, "file_name": name,
                            "width": im["width"], "height": im["height"]})
        manifest.append({"id": f"lvis_{image_id}", "file": f"images/{name}",
                         "width": im["width"], "height": im["height"], "sha256": sha256_of(dst)})

    keep = set(wanted)
    out_anns, next_id = [], 1
    for ann in anns:
        if ann["image_id"] not in keep:
            continue
        out_anns.append({
            "id": next_id,
            "image_id": ann["image_id"],
            "category_id": ann["unified"],
            "segmentation": ann["segmentation"],
            "area": ann["area"],
            "bbox": ann["bbox"],
            "iscrowd": 0,
        })
        next_id += 1

    annotations = {
        "info": {"description": f"{DATASET} — LVIS val 重工业子集", "date_created": date.today().isoformat()},
        "licenses": [{"id": 1, "name": "COCO images + LVIS annotations"}],
        "images": coco_images,
        "annotations": out_anns,
        "categories": [{"id": cid, "name": name, "supercategory": "industrial"}
                       for cid, name in CATEGORY_NAMES.items()],
    }
    (out / "annotations.json").write_text(json.dumps(annotations, ensure_ascii=False) + "\n", encoding="utf-8")

    per_cat = Counter(CATEGORY_NAMES[a["category_id"]] for a in out_anns)
    (out / "MANIFEST.json").write_text(json.dumps({
        "dataset": DATASET,
        "built": date.today().isoformat(),
        "images": manifest,
        "instances": dict(per_cat),
        "coco_overlap_categories": sorted(CATEGORY_NAMES[c] for c in COCO_OVERLAP),
        "min_instance_area_px": MIN_AREA,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"{DATASET}: {len(coco_images)} images, {len(out_anns)} instances, per-category {dict(per_cat)}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 industrial20 固定评测集")
    parser.add_argument("mode", choices=["select", "build"])
    args = parser.parse_args(argv)
    return select() if args.mode == "select" else build()


if __name__ == "__main__":
    raise SystemExit(main())

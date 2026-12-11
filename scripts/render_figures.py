"""生成报告用图：数据预览、四方案对比图、指标柱状图。

    python scripts/render_figures.py

产物（docs/figures/）：
    data_industrial20.jpg        20 张评测图的真值框
    montage_compare.jpg          3 个代表样本 × 5 行（GT + 4 个方案）的掩模叠图
    compare_metrics.png          各方案 box/mask AP 柱状图
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
DS = ROOT / "data" / "processed" / "industrial20"
FIGS = ROOT / "docs" / "figures"
METHODS = ["yolov8s_seg", "yolo26s_seg", "rfdetr_seg_2xl", "sam3_1"]
LABELS = {"yolov8s_seg": "YOLOv8s-seg", "yolo26s_seg": "YOLO26s-seg",
          "rfdetr_seg_2xl": "RF-DETR-Seg-2XL", "sam3_1": "SAM 3.1"}
COLORS = {1: (255, 70, 70), 2: (70, 150, 255), 3: (60, 200, 130), 4: (255, 200, 0), 5: (230, 80, 230)}
CAT = {1: "truck", 2: "train", 3: "boat", 4: "machinery", 5: "tank"}


def _decode(rle: dict) -> np.ndarray:
    from pycocotools import mask as mask_utils

    counts = rle["counts"].encode("ascii") if isinstance(rle["counts"], str) else rle["counts"]
    return mask_utils.decode({"size": rle["size"], "counts": counts}).astype(bool)


def _overlay(base: Image.Image, preds: list[dict], score_thr: float = 0.3, alpha: float = 0.45) -> Image.Image:
    """把预测掩模半透明叠加到原图，并在框上写类别。"""
    arr = np.asarray(base.convert("RGB"), dtype=np.float32)
    canvas = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    for p in preds:
        if p["score"] < score_thr:
            continue
        mask = _decode(p["segmentation"])
        if mask.shape != arr.shape[:2]:
            continue
        color = COLORS.get(p["category_id"], (255, 255, 255))
        layer = np.zeros((*mask.shape, 4), dtype=np.uint8)
        layer[mask] = (*color, int(255 * alpha))
        canvas = Image.alpha_composite(canvas, Image.fromarray(layer))
        x, y, w, h = p["bbox"]
        draw.rectangle([x, y, x + w, y + h], outline=(*color, 255), width=2)
        draw.text((x + 2, max(0, y - 11)), f"{CAT.get(p['category_id'], '?')} {p['score']:.2f}",
                  fill=(*color, 255))
    return Image.alpha_composite(base.convert("RGBA"), canvas).convert("RGB")


def data_sheet() -> None:
    ann = json.loads((DS / "annotations.json").read_text(encoding="utf-8"))
    by_img: dict[int, list[dict]] = {}
    for a in ann["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    W, H, cols = 300, 225, 5
    rows = (len(ann["images"]) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H), "white")
    draw = ImageDraw.Draw(sheet)
    for i, im in enumerate(sorted(ann["images"], key=lambda x: x["id"])):
        img = Image.open(DS / "images" / im["file_name"]).convert("RGB")
        sx, sy = W / img.width, H / img.height
        tile = img.resize((W, H))
        d = ImageDraw.Draw(tile)
        for a in by_img.get(im["id"], []):
            x, y, w, h = a["bbox"]
            color = COLORS.get(a["category_id"], (255, 255, 255))
            d.rectangle([x * sx, y * sy, (x + w) * sx, (y + h) * sy], outline=color, width=2)
        sheet.paste(tile, ((i % cols) * W, (i // cols) * H))
        draw.text(((i % cols) * W + 3, (i // cols) * H + 3), f"{im['file_name'][:-4]}", fill="yellow")
    FIGS.mkdir(parents=True, exist_ok=True)
    sheet.save(FIGS / "data_industrial20.jpg", quality=88)
    print("wrote data_industrial20.jpg")


def compare_montage(samples: list[int]) -> None:
    ann = json.loads((DS / "annotations.json").read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    gt_by_img: dict[int, list[dict]] = {}
    for a in ann["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a)
    preds = {}
    for m in METHODS:
        path = ROOT / "outputs" / m / "pred_coco.json"
        data = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
        for p in data:
            preds.setdefault((m, p["image_id"]), []).append(p)

    W, H = 480, 360
    rows = [("GT", None)] + [(LABELS[m], m) for m in METHODS]
    sheet = Image.new("RGB", (len(samples) * W, len(rows) * (H + 22)), "white")
    draw = ImageDraw.Draw(sheet)
    for col, image_id in enumerate(samples):
        base = Image.open(DS / "images" / files[image_id]).convert("RGB")
        for row, (label, method) in enumerate(rows):
            if method is None:
                tile = base.resize((W, H))
                d = ImageDraw.Draw(tile)
                sx, sy = W / base.width, H / base.height
                for a in gt_by_img.get(image_id, []):
                    x, y, w, h = a["bbox"]
                    c = COLORS.get(a["category_id"], (255, 255, 255))
                    d.rectangle([x * sx, y * sy, (x + w) * sx, (y + h) * sy], outline=c, width=2)
            else:
                tile = _overlay(base, preds.get((method, image_id), [])).resize((W, H))
            x0, y0 = col * W, row * (H + 22)
            draw.rectangle([x0, y0, x0 + W, y0 + 20], fill="black")
            draw.text((x0 + 4, y0 + 4), f"{label} · {files[image_id][:-4]}", fill="white")
            sheet.paste(tile, (x0, y0 + 22))
    sheet.save(FIGS / "montage_compare.jpg", quality=88)
    print("wrote montage_compare.jpg")


def metrics_chart() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names, box, mask, tps = [], [], [], []
    for m in METHODS:
        data = json.loads((ROOT / "outputs" / m / "metrics.json").read_text(encoding="utf-8"))["metrics"]
        names.append(LABELS[m])
        box.append(data.get("box_ap", 0))
        mask.append(data.get("mask_ap", 0))
        tps.append(data.get("inference_s_per_image", 0))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), dpi=150)
    x = np.arange(len(names))
    axes[0].bar(x - 0.2, box, 0.4, label="box AP", color="#4c72b0")
    axes[0].bar(x + 0.2, mask, 0.4, label="mask AP", color="#dd8452")
    axes[0].set_xticks(x, names, rotation=15, fontsize=8)
    axes[0].set_ylabel("AP (IoU 0.50:0.95)")
    axes[0].set_title("accuracy on industrial20", fontsize=9)
    axes[0].legend(fontsize=7)
    axes[0].grid(axis="y", alpha=0.3)
    axes[1].bar(x, tps, color="#55a868")
    axes[1].set_xticks(x, names, rotation=15, fontsize=8)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("s / image (log)")
    axes[1].set_title("latency per image (RTX 3090)", fontsize=9)
    axes[1].grid(axis="y", alpha=0.3)
    for i, v in enumerate(tps):
        axes[1].text(i, v * 1.15, f"{v:.3f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(FIGS / "compare_metrics.png")
    print("wrote compare_metrics.png")


def main() -> int:
    data_sheet()
    ann = json.loads((DS / "annotations.json").read_text(encoding="utf-8"))
    files = {im["id"]: im["file_name"] for im in ann["images"]}
    counts: dict[int, int] = {}
    for a in ann["annotations"]:
        counts[a["category_id"]] = counts.get(a["category_id"], 0) + 1
    # 每个工业类别挑一个实例最多的样本做对比行
    samples = []
    for cat in (4, 5, 1):
        best = max(ann["images"], key=lambda im: sum(1 for a in ann["annotations"]
                                                     if a["image_id"] == im["id"] and a["category_id"] == cat))
        if best["id"] not in samples:
            samples.append(best["id"])
    samples = samples[:3]
    print("compare samples:", [files[i] for i in samples])
    compare_montage(samples)
    metrics_chart()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

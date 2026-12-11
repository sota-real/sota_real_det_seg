"""RF-DETR-Seg 适配器（Roboflow，2026 年实时实例分割 SOTA，Apache 2.0）。

权重由 rfdetr 包自动从 Hugging Face / Roboflow CDN 下载到 ``~/.cache``，
不放进本项目 ``weights/``（写清路径即可）。
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sota_real_det_seg.methods.common import COCO_NAME_TO_UNIFIED, write_outputs

# 包内的类名 → 构造器；2XL 是 2026-12 公开 Apache 2.0 版本里最强的 seg 尺寸
SIZES = {
    "nano": "RFDETRSegNano",
    "small": "RFDETRSegSmall",
    "medium": "RFDETRSegMedium",
    "large": "RFDETRSegLarge",
    "xlarge": "RFDETRSegXLarge",
    "2xlarge": "RFDETRSeg2XLarge",
}


def run(method: str, images: Path, out_dir: Path, size: str = "2xlarge", threshold: float = 0.001) -> dict:
    import rfdetr

    ctor = getattr(rfdetr, SIZES[size])
    t0 = time.time()
    model = ctor()
    load_s = time.time() - t0

    paths = sorted(images.iterdir())
    preds, timings = [], []
    for idx, path in enumerate(paths):
        t0 = time.time()
        det = model.predict(Image.open(path).convert("RGB"), threshold=threshold)
        if idx > 0:
            timings.append(time.time() - t0)
        if det is None or len(det) == 0:
            continue
        class_names = list(getattr(model, "class_names", []) or [])
        for i in range(len(det)):
            # rfdetr 的 class_id 是 COCO 的 1-based 类别 id（8=truck、9=boat），不是列表下标
            ci = int(det.class_id[i])
            name = class_names[ci - 1] if 1 <= ci <= len(class_names) else ""
            unified = COCO_NAME_TO_UNIFIED.get(name)
            if unified is None:
                continue
            x1, y1, x2, y2 = det.xyxy[i].tolist()
            mask = det.mask[i] if det.mask is not None else None
            if mask is None:
                continue
            preds.append({
                "image_id": int(path.stem),
                "category_id": unified,
                "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                "score": float(det.confidence[i]),
                "segmentation": _rle(mask),
            })

    import torch

    payload = {
        "per_image_s": timings,
        "median_s": statistics.median(timings) if timings else None,
        "mean_s": statistics.fmean(timings) if timings else None,
        "load_s": load_s,
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if torch.cuda.is_available() else None,
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "size": size,
        "num_images": len(paths),
    }
    write_outputs(out_dir, preds, payload)
    print(f"[{method}] {len(preds)} instances / {len(paths)} images; median "
          f"{payload['median_s']:.3f}s; vram {payload['vram_peak_gb']}GB")
    return payload


def _rle(mask: np.ndarray) -> dict:
    from pycocotools import mask as mask_utils

    binary = np.asfortranarray((np.asarray(mask) > 0.5).astype(np.uint8))
    rle = mask_utils.encode(binary)
    rle["counts"] = rle["counts"].decode("ascii")
    return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": rle["counts"]}

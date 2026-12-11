"""Ultralytics YOLO 系列（YOLOv8-seg / YOLO26-seg）实例分割适配器。

用法（由 CLI 调用）：
    run("yolov8s_seg", images, out_dir, weights=/home/hrzn/D/models/seg_models/yolov8s-seg.pt)

输出 COCO results：只保留能映射到统一类别（truck / train / boat）的实例。
计时口径：只计 model.predict 的推理（含预处理与 NMS），预热 1 张后取逐张耗时。
"""

from __future__ import annotations

import statistics
import time
from pathlib import Path

import numpy as np
from PIL import Image

from sota_real_det_seg.methods.common import COCO_NAME_TO_UNIFIED, write_outputs


def run(method: str, images: Path, out_dir: Path, weights: Path, imgsz: int = 640,
        conf: float = 0.001, half: bool = True) -> dict:
    import torch
    from ultralytics import YOLO

    t0 = time.time()
    model = YOLO(str(weights))
    device = 0 if torch.cuda.is_available() else "cpu"
    model.to(device)
    load_s = time.time() - t0

    paths = sorted(images.iterdir())
    preds, timings = [], []
    for idx, path in enumerate(paths):
        t0 = time.time()
        results = model.predict(Image.open(path).convert("RGB"), imgsz=imgsz, conf=conf,
                                half=half and device != "cpu", device=device, verbose=False)
        if device != "cpu":
            torch.cuda.synchronize()
        if idx > 0:
            timings.append(time.time() - t0)
        res = results[0]
        if res.masks is None:
            continue
        names = res.names
        for mask, box, score, cls in zip(res.masks.data.cpu().numpy(), res.boxes.xyxy.cpu().numpy(),
                                         res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            unified = COCO_NAME_TO_UNIFIED.get(names[int(cls)])
            if unified is None:
                continue
            preds.append({
                "image_id": int(path.stem),
                "category_id": unified,
                "bbox": [float(box[0]), float(box[1]), float(box[2] - box[0]), float(box[3] - box[1])],
                "score": float(score),
                "segmentation": _rle(mask),
            })

    payload = {
        "per_image_s": timings,
        "median_s": statistics.median(timings) if timings else None,
        "mean_s": statistics.fmean(timings) if timings else None,
        "load_s": load_s,
        "vram_peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 3) if device != "cpu" else None,
        "device": "cuda" if device != "cpu" else "cpu",
        "weights": str(weights),
        "imgsz": imgsz,
        "half": bool(half and device != "cpu"),
        "num_images": len(paths),
    }
    write_outputs(out_dir, preds, payload)
    print(f"[{method}] {len(preds)} instances / {len(paths)} images; median "
          f"{payload['median_s']:.3f}s; vram {payload['vram_peak_gb']}GB")
    return payload


def _rle(mask: np.ndarray) -> dict:
    from pycocotools import mask as mask_utils

    binary = np.asfortranarray((mask > 0.5).astype(np.uint8))
    rle = mask_utils.encode(binary)
    rle["counts"] = rle["counts"].decode("ascii")
    return {"size": [int(binary.shape[0]), int(binary.shape[1])], "counts": rle["counts"]}

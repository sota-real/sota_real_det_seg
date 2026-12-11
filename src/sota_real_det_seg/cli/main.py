"""命令行入口：``sota-real-det-seg {info,eval,report}``。

    sota-real-det-seg info
    sota-real-det-seg eval --methods yolov8s_seg,yolo26s_seg,rfdetr_seg_2xl,sam3_1
    sota-real-det-seg report
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from sota_real_det_seg import __version__
from sota_real_det_seg.metrics import evaluate, load_gt, summarize_counts
from sota_real_det_seg.paths import (
    dataset_dir,
    docs_dir,
    metrics_dir,
    outputs_dir,
    repo_root,
    weights_dir,
)
from sota_real_det_seg.types import MethodResult

# 方案名 → (适配器, 说明)
METHODS = {
    "yolov8s_seg": ("yolo", "YOLOv8s-seg（Ultralytics，AGPL-3.0）"),
    "yolo26s_seg": ("yolo", "YOLO26s-seg（Ultralytics 2026 端到端，AGPL-3.0）"),
    "rfdetr_seg_2xl": ("rfdetr", "RF-DETR-Seg-2XL（Roboflow，2026 实时分割 SOTA，Apache-2.0）"),
    "sam3_1": ("sam3", "SAM 3.1（Meta，开放词表文本提示实例分割）"),
}
GT = dataset_dir() / "annotations.json"
IMAGES = dataset_dir() / "images"


def _collect_metrics(outputs: Path | None = None) -> dict:
    root = outputs or outputs_dir()
    methods: dict[str, object] = {}
    if root.is_dir():
        for child in sorted(root.iterdir()):
            metrics_file = child / "metrics.json"
            if child.is_dir() and metrics_file.is_file():
                methods[child.name] = json.loads(metrics_file.read_text(encoding="utf-8"))
    return {"version": __version__, "methods": methods}


def write_summary(outputs: Path | None = None) -> Path:
    summary = _collect_metrics(outputs)
    summary["dataset"] = {"name": dataset_dir().name, "annotations": str(GT.relative_to(repo_root())),
                          "instances": summarize_counts(GT), "num_images": len(load_gt(GT)["images"])}
    target = metrics_dir() / "summary.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def cmd_info(_: argparse.Namespace) -> int:
    print(f"sota_real_det_seg {__version__}")
    print(f"repo    : {repo_root()}")
    print(f"dataset : {dataset_dir()} ({len(load_gt(GT)['images'])} images)")
    print(f"outputs : {outputs_dir()}")
    print(f"weights : {weights_dir()}")
    produced = _collect_metrics()["methods"]
    print(f"methods : {', '.join(produced) if produced else '（尚未产出 metrics.json）'}")
    print(f"available: {', '.join(METHODS)}")
    return 0


def _run_one(method: str) -> None:
    if method not in METHODS:
        raise SystemExit(f"未知方案 {method}，可选：{', '.join(METHODS)}")
    kind = METHODS[method][0]
    out_dir = outputs_dir() / method
    if kind == "yolo":
        from sota_real_det_seg.methods import yolo

        weights = weights_dir() / f"{method.replace('_seg', '')}-seg.pt"
        yolo.run(method, IMAGES, out_dir, weights=weights)
    elif kind == "rfdetr":
        from sota_real_det_seg.methods import rfdetr_seg

        rfdetr_seg.run(method, IMAGES, out_dir, size="2xlarge")
    else:
        from sota_real_det_seg.methods import sam3

        sam3.run(method, IMAGES, out_dir, GT)


def _score(method: str) -> MethodResult:
    kind, note = METHODS[method]
    out_dir = outputs_dir() / method
    pred = out_dir / "pred_coco.json"
    if not pred.is_file():
        raise SystemExit(f"{method} 没有 pred_coco.json，先跑 eval")
    metrics = evaluate(pred, GT)
    timings = json.loads((out_dir / "timings.json").read_text(encoding="utf-8"))
    metrics["inference_s_per_image"] = round(timings.get("median_s") or 0.0, 4)
    if timings.get("vram_peak_gb"):
        metrics["vram_peak_gb"] = timings["vram_peak_gb"]
    metrics["load_s"] = round(timings.get("load_s") or 0.0, 2)
    result = MethodResult(
        method=method,
        dataset=dataset_dir().name,
        metrics=metrics,
        artifacts={"pred_coco.json": str(pred.relative_to(repo_root())),
                   "timings.json": str((out_dir / "timings.json").relative_to(repo_root()))},
        notes=f"{note}；计时=单张推理中位数（预热后，不含权重加载）；"
              f"闭集模型仅能输出 truck/train/boat，machinery 与 storage tank 记为未覆盖。",
    )
    (out_dir / "metrics.json").write_text(
        json.dumps(result.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 归档到方案文档目录（docs/methods/<method>/results/metrics.json）
    archive = docs_dir() / "methods" / method / "results" / "metrics.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_dir / "metrics.json", archive)
    print(f"[{method}] box_ap50={metrics.get('box_ap50')} mask_ap50={metrics.get('mask_ap50')} "
          f"mask_ap={metrics.get('mask_ap')} {metrics.get('inference_s_per_image')}s/img")
    return result


def cmd_eval(args: argparse.Namespace) -> int:
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    for method in methods:
        print(f"=== {method}")
        _run_one(method)
        _score(method)
    target = write_summary()
    print(f"wrote {target.relative_to(repo_root())}")
    return 0


def cmd_report(_: argparse.Namespace) -> int:
    target = write_summary()
    print(f"wrote {target.relative_to(repo_root())}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sota-real-det-seg", description="检测 / 实例分割 SOTA 实验 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    info = sub.add_parser("info", help="打印路径、数据集与已产出的方案")
    info.set_defaults(func=cmd_info)

    ev = sub.add_parser("eval", help="跑指定方案并计算统一指标")
    ev.add_argument("--methods", default=",".join(METHODS), help="逗号分隔，默认全部")
    ev.set_defaults(func=cmd_eval)

    report = sub.add_parser("report", help="汇总 outputs/*/metrics.json 到 docs/metrics/raw/summary.json")
    report.set_defaults(func=cmd_report)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv if argv is not None else sys.argv[1:])
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

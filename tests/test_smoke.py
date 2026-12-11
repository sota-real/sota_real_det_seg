from __future__ import annotations

import json

from sota_real_det_seg import __version__
from sota_real_det_seg.cli.main import METHODS, _collect_metrics, main
from sota_real_det_seg.metrics import evaluate, summarize_counts
from sota_real_det_seg.paths import dataset_dir, docs_dir, outputs_dir, repo_root
from sota_real_det_seg.types import MethodResult


def test_version():
    assert __version__


def test_paths_point_into_repo():
    root = repo_root()
    assert (root / "README.md").is_file()
    assert docs_dir().is_dir()
    assert outputs_dir().is_dir()


def test_method_result_roundtrip():
    result = MethodResult(method="demo", dataset="industrial20", metrics={"mask_ap": 0.5}, notes="smoke")
    payload = result.to_dict()
    assert payload["metrics"]["mask_ap"] == 0.5
    assert payload["dataset"] == "industrial20"


def test_collect_metrics(tmp_path):
    method = tmp_path / "demo"
    method.mkdir()
    (method / "metrics.json").write_text(json.dumps({"mask_ap": 0.4}), encoding="utf-8")
    summary = _collect_metrics(tmp_path)
    assert summary["methods"]["demo"]["mask_ap"] == 0.4


def test_cli_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "sota_real_det_seg" in out
    for name in METHODS:
        assert name in out


def test_dataset_contract():
    """固定评测集：20 张、5 类、图片与标注一一对应。"""
    ds = dataset_dir()
    ann = json.loads((ds / "annotations.json").read_text(encoding="utf-8"))
    assert len(ann["images"]) == 20
    assert sorted(c["name"] for c in ann["categories"]) == sorted(
        ["truck", "train", "boat", "machinery", "storage tank"])
    files = {p.name for p in (ds / "images").iterdir() if p.suffix == ".jpg"}
    assert {im["file_name"] for im in ann["images"]} <= files
    counts = summarize_counts(ds / "annotations.json")
    assert sum(counts.values()) == len(ann["annotations"])
    assert counts["machinery"] > 0 and counts["storage tank"] > 0


def test_evaluate_empty_predictions():
    """没有预测时不崩：整体 AP 缺省，逐类 AP 记 0。"""
    metrics = evaluate(_empty_pred(), dataset_dir() / "annotations.json")
    assert "mask_ap" not in metrics
    assert metrics["ap_machinery"] == 0.0


def _empty_pred():
    import tempfile
    from pathlib import Path

    path = Path(tempfile.mkdtemp()) / "pred_coco.json"
    path.write_text("[]", encoding="utf-8")
    return path

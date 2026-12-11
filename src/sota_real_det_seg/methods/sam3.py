"""SAM 3.x 适配器：把推理委托给 a_model_down/sam3 的独立环境（子进程）。

SAM 3 的依赖（torch 版本、bpe 资源）与本项目 venv 不同，所以不直接 import，
而是调用 ``a_model_down/sam3/.venv/bin/python a_model_down/sam3/predict_coco.py``，
由它输出同样格式的 ``pred_coco.json`` + ``timings.json``。
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from sota_real_det_seg.methods.common import SAM3_PROMPTS, load_timings, write_outputs
from sota_real_det_seg.paths import sam3_checkpoint_dir, sam3_predict_script, sam3_python


def run(method: str, images: Path, out_dir: Path, gt_path: Path,
        checkpoint: Path | None = None, python: Path | None = None, script: Path | None = None) -> dict:
    python = python or sam3_python()
    script = script or sam3_predict_script()
    if not python.is_file():
        raise SystemExit(f"找不到 SAM 3 环境：{python}\n先执行 a_model_down/sam3/setup_env.sh")
    if not script.is_file():
        raise SystemExit(f"找不到推理脚本：{script}")

    if checkpoint is None:
        # 优先用 SAM 3.1（2026-03 发布，官方称可直接替换 SAM 3）；
        # 加载到 image model 时只会缺 4 个 inst_interactivity 的 conv 权重（本项目不用交互式分割）
        for candidate in (
            sam3_checkpoint_dir() / "sam3.1_multiplex.pt",          # seg_models/sam3.1
            sam3_checkpoint_dir().parent / "sam3/sam3.pt",           # seg_models/sam3（官方 image ckpt）
        ):
            if candidate.is_file():
                checkpoint = candidate
                break
        if checkpoint is None:
            raise SystemExit("找不到 SAM 3 权重；先执行 a_model_down/sam3/download.sh")

    out_dir.mkdir(parents=True, exist_ok=True)
    prompts = out_dir / "prompts.json"
    prompts.write_text(json.dumps({str(k): v for k, v in SAM3_PROMPTS.items()}, ensure_ascii=False),
                       encoding="utf-8")

    cmd = [str(python), str(script), "--images", str(images), "--gt", str(gt_path),
           "--out", str(out_dir), "--checkpoint", str(checkpoint), "--prompts", str(prompts)]
    subprocess.run(cmd, check=True)
    payload = load_timings(out_dir)
    if not (out_dir / "pred_coco.json").is_file():
        write_outputs(out_dir, [], payload, notes="SAM 3 未产出预测")
    print(f"[{method}] median {payload.get('median_s')}s/img; vram {payload.get('vram_peak_gb')}GB")
    return payload

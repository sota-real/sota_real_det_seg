"""统一路径约定（所有脚本、适配器、测试都从这里取路径）。

环境变量前缀 ``SOTA_REAL_DET_SEG``：
- ``SOTA_REAL_DET_SEG_WEIGHTS``     覆盖模型权重根目录（默认 ``<models>/seg_models``）；
- ``SOTA_REAL_DET_SEG_A_MODEL_DOWN`` 覆盖 a_model_down 根目录（默认 ``<models>/a_model_down``）。
"""

from __future__ import annotations

import os
from pathlib import Path

ENV_PREFIX = "SOTA_REAL_DET_SEG"


def repo_root() -> Path:
    """仓库根目录（src/<pkg>/paths.py 往上两级）。"""
    return Path(__file__).resolve().parents[2]


def models_root() -> Path:
    """``/home/hrzn/D/models``：本仓库位于 ``<models>/test/sota_real_det_seg``。"""
    return repo_root().parents[1]


def _override(name: str, default: Path) -> Path:
    value = os.environ.get(f"{ENV_PREFIX}_{name}")
    return Path(value).expanduser() if value else default


def data_dir() -> Path:
    return repo_root() / "data"


def raw_dir() -> Path:
    return data_dir() / "raw"


def processed_dir() -> Path:
    return data_dir() / "processed"


def dataset_dir() -> Path:
    """固定评测集：20 张重工业 / 工程机械场景（LVIS val 标注）。"""
    return processed_dir() / "industrial20"


def outputs_dir() -> Path:
    return repo_root() / "outputs"


def docs_dir() -> Path:
    return repo_root() / "docs"


def figures_dir() -> Path:
    return docs_dir() / "figures"


def metrics_dir() -> Path:
    return docs_dir() / "metrics" / "raw"


def weights_dir() -> Path:
    """模型权重根目录（YOLO / SAM 3.1 / RF-DETR 都按类别归档在 ``seg_models``）。"""
    return _override("WEIGHTS", models_root() / "seg_models")


def a_model_down_dir() -> Path:
    """a_model_down：SAM 3 的独立运行环境与直跑脚本所在目录。"""
    return _override("A_MODEL_DOWN", models_root() / "a_model_down")


def sam3_python() -> Path:
    """SAM 3 独立环境的解释器（torch 与 sam3 的版本与本项目 venv 不同，用子进程调用）。"""
    return a_model_down_dir() / "sam3" / ".venv" / "bin" / "python"


def sam3_predict_script() -> Path:
    return a_model_down_dir() / "sam3" / "predict_coco.py"


def sam3_checkpoint_dir() -> Path:
    return weights_dir() / "sam3.1"

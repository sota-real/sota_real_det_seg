#!/usr/bin/env bash
# 下载 YOLO 系列评测权重到 $SOTA_REAL_DET_SEG_WEIGHTS（默认 <仓库>/../seg_models）。
#
#   scripts/download_weights.sh            # yolov8s-seg.pt + yolo26s-seg.pt
#   scripts/download_weights.sh yolov8s    # 只下 YOLOv8s-seg
#   scripts/download_weights.sh yolo26s    # 只下 YOLO26s-seg
#
# RF-DETR-Seg-2XL 由 rfdetr 包在首次推理时自动下载；SAM 3.1 需独立环境，见文末提示。
# 环境变量：
#   SOTA_REAL_DET_SEG_WEIGHTS  权重根目录（默认 <仓库>/../seg_models，与 paths.py 一致）
#   PYTHON_BIN                 带 ultralytics 的 python（默认 .venv > uv run > python3）
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
WEIGHTS_DIR="${SOTA_REAL_DET_SEG_WEIGHTS:-$(cd "$PROJECT/.." && pwd)/seg_models}"
TARGET="${1:-all}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "$PROJECT/.venv/bin/python" ]]; then
    PYTHON_BIN="$PROJECT/.venv/bin/python"
  elif command -v uv >/dev/null 2>&1; then
    PYTHON_BIN="uv run --project $PROJECT python"
  else
    PYTHON_BIN=python3
  fi
fi

case "$TARGET" in
  yolov8s) NAMES="yolov8s-seg.pt" ;;
  yolo26s) NAMES="yolo26s-seg.pt" ;;
  all)     NAMES="yolov8s-seg.pt yolo26s-seg.pt" ;;
  *) echo "用法: $0 [yolov8s|yolo26s|all]" >&2; exit 2 ;;
esac

mkdir -p "$WEIGHTS_DIR"
WEIGHTS_DIR="$WEIGHTS_DIR" NAMES="$NAMES" $PYTHON_BIN - <<'PY'
import os
from pathlib import Path

from ultralytics import YOLO

out = Path(os.environ["WEIGHTS_DIR"])
os.chdir(out)  # ultralytics 默认把权重下到当前目录
for name in os.environ["NAMES"].split():
    if (out / name).is_file():
        print(f"已存在，跳过: {out / name}")
        continue
    YOLO(name)  # 触发 ultralytics 自动下载
    if not (out / name).is_file():
        raise SystemExit(f"下载失败: {name}")
    print(f"OK {out / name}")
PY

echo "==> 完成，权重目录: $WEIGHTS_DIR"
echo "    运行前设置：export SOTA_REAL_DET_SEG_WEIGHTS=$WEIGHTS_DIR"
cat <<'EOF'

提示：
- RF-DETR-Seg-2XL 由 rfdetr 包首次推理自动下载到 ~/.cache/roboflow/models/，无需本脚本。
- SAM 3.1 需要独立环境与预测脚本（本仓库不包含）：
    权重   ModelScope facebook/sam3 -> sam3.1_multiplex.pt，放到 $SOTA_REAL_DET_SEG_WEIGHTS/sam3.1/
    环境   $SOTA_REAL_DET_SEG_A_MODEL_DOWN/sam3/{setup_env.sh,download.sh,predict_coco.py}
EOF

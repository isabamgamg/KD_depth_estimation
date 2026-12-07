#!/bin/bash
# RGB-only evaluation of the KD checkpoint on each MS2 split (no image saving).
# Run inside the monother conda env.
#   bash test_half.sh                          # GPU 0: test_day test_night test_rainy
#   GPU=1 bash test_half.sh                    # use GPU 1
#   GPU=1 bash test_half.sh test_rainy         # only the given split(s)
# Results: each split's metrics are appended to half.txt as soon as that split finishes.
# Logs: results/half/<split>.log

cd "$(dirname "$0")" || exit 1
set -o pipefail

GPU=${GPU:-0}
CKPT=${CKPT:-./depth_anything_finetune/ZoeDepthDualv1_24-Nov_16-26-f0bc547a328c_best.pt}
LOG_DIR=${LOG_DIR:-./results/half}
OUT=${OUT:-./half.txt}
SPLITS=("$@")
if [ ${#SPLITS[@]} -eq 0 ]; then
  SPLITS=(test_day test_night test_rainy)
fi
mkdir -p "$LOG_DIR"

for m in "${SPLITS[@]}"; do
  echo "========== $m (GPU $GPU) =========="
  if CUDA_VISIBLE_DEVICES=$GPU python -u evaluate_rgb.py \
      --testmode "$m" --pretrained_resource "local::$CKPT" 2>&1 | tee "$LOG_DIR/$m.log"; then
    # the two lines after "<split> (rgb GT): {...}" are the metric names and values
    result=$(grep -A2 "GT):" "$LOG_DIR/$m.log" | tail -n 2)
  else
    result="FAILED (see $LOG_DIR/$m.log)"
  fi
  printf '[%s] %s  ckpt=%s\n%s\n\n' "$(date '+%F %T')" "$m" "$(basename "$CKPT")" \
    "${result:-no result (see $LOG_DIR/$m.log)}" >> "$OUT"
done

echo "========== $OUT =========="
cat "$OUT"

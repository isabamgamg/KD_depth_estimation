#!/bin/bash
# Zero-shot RGB-only evaluation of the KD checkpoint on DrivingStereo (no image saving).
# Run inside the monother conda env.
#   bash test_ds.sh                          # GPU 0, half-size, all 4 sequences
#   GPU=1 bash test_ds.sh                    # use GPU 1
#   SIZE=full bash test_ds.sh                # full-size images and depth maps
#   bash test_ds.sh --max_samples 5          # extra arguments go to evaluate_drivingstereo.py
# Results: appended to drivingstereo.txt, one block of rows as each sequence finishes.
# Log: results/drivingstereo/<size>.log

cd "$(dirname "$0")" || exit 1
set -o pipefail

GPU=${GPU:-0}
CKPT=${CKPT:-./depth_anything_finetune/ZoeDepthDualv1_24-Nov_16-26-f0bc547a328c_best.pt}
CKPT=${CKPT#local::}
SIZE=${SIZE:-half}
OUT=${OUT:-./drivingstereo.txt}
LOG_DIR=${LOG_DIR:-./results/drivingstereo}
mkdir -p "$LOG_DIR"

CUDA_VISIBLE_DEVICES=$GPU python -u evaluate_drivingstereo.py \
  --pretrained_resource "local::$CKPT" --size "$SIZE" --out "$OUT" "$@" 2>&1 | tee "$LOG_DIR/$SIZE.log"

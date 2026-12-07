#!/bin/bash
# RGB-only evaluation of the baseline checkpoint, all results in base.txt (no image saving).
# Run inside the monother conda env.
#   bash test_base.sh          # DrivingStereo, then MS2 test_day / test_night / test_rainy
#   bash test_base.sh ds       # DrivingStereo only (metric and median-scaled rows)
#   bash test_base.sh ms2      # MS2 three splits only
#   GPU=1 bash test_base.sh    # use GPU 1
# Results are appended to base.txt as each sequence / split finishes.
# Logs: results/base/

cd "$(dirname "$0")" || exit 1

WHAT=${1:-all}
case "$WHAT" in
  all|ds|ms2) ;;
  *) echo "usage: bash test_base.sh [all|ds|ms2]"; exit 1 ;;
esac

# The checkpoint is fixed here, so a CKPT variable left in the shell cannot change it.
export CKPT=/SSD1/dayeon/baseline_model.pt
export GPU=${GPU:-0}
export OUT=${OUT:-./base.txt}
LOG_ROOT=${LOG_ROOT:-./results/base}

if [ "$WHAT" != ms2 ]; then
  echo "########## DrivingStereo (GPU $GPU) ##########"
  if ! LOG_DIR="$LOG_ROOT/drivingstereo" bash test_ds.sh; then
    printf '[%s] DrivingStereo FAILED (see %s)\n\n' "$(date '+%F %T')" "$LOG_ROOT/drivingstereo" >> "$OUT"
  fi
fi

if [ "$WHAT" != ds ]; then
  echo "########## MS2 (GPU $GPU) ##########"
  LOG_DIR="$LOG_ROOT/ms2" bash test_half.sh   # writes FAILED into $OUT itself if a split fails
fi

echo "========== $OUT =========="
cat "$OUT"

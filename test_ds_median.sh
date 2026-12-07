#!/bin/bash
# DrivingStereo evaluation with median scaling: each frame's prediction is multiplied by
# median(GT) / median(pred) before scoring. Run inside the monother conda env.
#   bash test_ds_median.sh                   # GPU 0, half-size, all 4 sequences
#   GPU=1 bash test_ds_median.sh             # use GPU 1
#   SIZE=full bash test_ds_median.sh         # full-size images and depth maps
# Results: appended to drivingstereo_median.txt, one row as each sequence finishes.
# Log: results/drivingstereo_median/<size>.log

cd "$(dirname "$0")" || exit 1
export OUT=${OUT:-./drivingstereo_median.txt}
export LOG_DIR=${LOG_DIR:-./results/drivingstereo_median}
exec bash test_ds.sh --median_only "$@"

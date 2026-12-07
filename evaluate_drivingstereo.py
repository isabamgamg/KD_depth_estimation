"""Zero-shot, RGB-only evaluation of a ZoeDepthDual (KD) checkpoint on DrivingStereo. Saves no images.

The model is built and loaded exactly as for MS2 (config ms2_teach_nofs); nothing is fine-tuned or
adapted. As in evaluate_rgb.py, the RGB image is passed as both inputs and the RGB branch is scored.

Two rows are reported:
    metric         the prediction as it is (zero-shot metric depth)
    median-scaled  each frame multiplied by median(GT) / median(pred) over valid pixels. This uses the
                   GT, so it measures relative depth quality only; do not report it as metric depth.
The "scale" column is the mean of that per-frame factor (1.0 = the predicted scale is right).
--median_only reports just the median-scaled rows (test_ds_median.sh).

    python evaluate_drivingstereo.py -p local::./depth_anything_finetune/ZoeDepthDualv1_xxx_best.pt
"""

import argparse
import contextlib
import io
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from evaluate_rgb import check_rgb_branch_in_checkpoint
from zoedepth.data.drivingstereo import get_drivingstereo_loader, list_sequences
from zoedepth.models.builder import build_model
from zoedepth.utils.arg_utils import parse_unknown
from zoedepth.utils.config import get_config
from zoedepth.utils.misc import RunningAverage, RunningAverageDict, compute_metrics

METRICS = ["a1", "a2", "a3", "abs_rel", "rmse", "log_10", "rmse_log", "silog", "sq_rel"]


class Scores:
    def __init__(self):
        self.metric = RunningAverageDict()
        self.scaled = RunningAverageDict()
        self.scale = RunningAverage()

    def update(self, metric, scaled, scale):
        self.metric.update(metric)
        self.scaled.update(scaled)
        self.scale.append(scale)

    def rows(self, name, median_only=False):
        n = self.scale.count
        if n == 0:
            return [f"{name} | 0 | no valid frames"]
        protocols = [("median-scaled", self.scaled.get_value(), f"{self.scale.get_value():.3f}")]
        if not median_only:
            protocols.insert(0, ("metric", self.metric.get_value(), "-"))
        rows = []
        for protocol, values, scale in protocols:
            numbers = " | ".join(f"{values[k]:.5f}" for k in METRICS)
            rows.append(f"{name} | {n} | {protocol} | {numbers} | {scale}")
        return rows


def report(lines, out_path):
    text = "\n".join(lines)
    print(text)
    with open(out_path, "a") as f:
        f.write(text + "\n")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--pretrained_resource", required=True, help="local::/path/to/checkpoint.pt")
    parser.add_argument("--data_path", default="/SSD1/dayeon/DrivingStereo/test")
    parser.add_argument("--size", default="half", choices=["half", "full"])
    parser.add_argument("--seq", nargs="+", help="sequence folder names (default: all)")
    parser.add_argument("--min_depth", type=float, default=1e-3)
    parser.add_argument("--max_depth", type=float, default=80.0, help="depth cap in metres, 80 as in the MS2 evaluation")
    parser.add_argument("--max_samples", type=int, default=0, help="first N frames of each sequence (0 = all)")
    parser.add_argument("--median_only", action="store_true", help="report only the median-scaled rows (uses GT)")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", default="./drivingstereo.txt", help="results are appended to this file")
    args, unknown = parser.parse_known_args()

    # "ms2thermal" here is the configuration the model was trained with, not the data that is evaluated.
    overrides = {"config_version": "ms2_teach_nofs", **parse_unknown(unknown)}
    config = get_config("zoedepth_rgbt", "eval", "ms2thermal", pretrained_resource=args.pretrained_resource,
                        **overrides)
    config.distributed = False
    with contextlib.redirect_stdout(io.StringIO()):  # the model prints every parameter name while building
        model = build_model(config).cuda().eval()
    check_rgb_branch_in_checkpoint(model, args.pretrained_resource)
    print(f"Loaded {args.pretrained_resource}")

    sequences = args.seq or list_sequences(args.data_path, args.size)
    input_size = tuple(config.img_size)  # (256, 640)
    eval_args = dict(garg_crop=False, eigen_crop=False, min_depth_eval=args.min_depth, max_depth_eval=args.max_depth)

    report([f"[{time.strftime('%F %T')}] DrivingStereo {args.size}-size zero-shot"
            f"  ckpt={os.path.basename(args.pretrained_resource)}"
            f"  input={input_size[1]}x{input_size[0]}  cap={args.max_depth:g}m"
            + ("  per-frame median scaling with GT" if args.median_only else "")
            + (f"  max_samples={args.max_samples}" if args.max_samples else ""),
            "sequence | frames | protocol | " + " | ".join(METRICS) + " | scale"], args.out)

    overall = Scores()
    for seq in sequences:
        loader = get_drivingstereo_loader(args.data_path, args.size, [seq], num_workers=args.workers,
                                          input_size=input_size, min_depth=args.min_depth, max_depth=args.max_depth)
        total = min(args.max_samples, len(loader)) if args.max_samples else len(loader)
        scores = Scores()
        for i, sample in tqdm(enumerate(loader), total=total, desc=seq):
            rgb = sample["image"].cuda()
            gt, valid = sample["depth"], sample["mask"]
            if valid.any():
                pred = model(rgb, rgb)[0]["metric_depth"]  # [0] = RGB branch
                pred = F.interpolate(pred, gt.shape[-2:], mode="bilinear", align_corners=True)
                scale = (gt[valid].median() / pred[valid.cuda()].median().cpu()).item()
                metric = compute_metrics(gt, pred, **eval_args)
                scaled = compute_metrics(gt, pred * scale, **eval_args)
                if not (np.isnan(metric["abs_rel"]) or np.isnan(scaled["abs_rel"])):
                    scores.update(metric, scaled, scale)
                    overall.update(metric, scaled, scale)
            if i + 1 >= total:
                break
        if scores.scale.count != total:
            print(f"{seq}: skipped {total - scores.scale.count} frames without usable depth")
        report(scores.rows(seq, args.median_only), args.out)  # written as soon as the sequence is done

    report(overall.rows("ALL", args.median_only) + [""], args.out)


if __name__ == "__main__":
    main()

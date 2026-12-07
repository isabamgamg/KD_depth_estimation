"""RGB-only evaluation of a ZoeDepthDual (KD) checkpoint on MS2. Saves no images.

Scores the same output as training validation (RGB branch against RGB-camera GT), without the
warping and the per-frame mask PNGs that evaluate_rgbt.py always writes.
The model takes two inputs. The RGB image is passed as both, so thermal is never fed to it;
the RGB branch does not read the second input.

    python evaluate_rgb.py --testmode test_day \
        --pretrained_resource local::./depth_anything_finetune/ZoeDepthDualv1_xxx_best.pt
"""

import argparse
import contextlib
import io

import numpy as np
import torch
from tqdm import tqdm

from zoedepth.data.data_thermal_rgbtd import RGBTDepthDataLoader
from zoedepth.models.builder import build_model
from zoedepth.utils.arg_utils import parse_unknown
from zoedepth.utils.config import get_config
from zoedepth.utils.misc import RunningAverageDict, compute_metrics


def check_rgb_branch_in_checkpoint(model, resource):
    """The repo loads checkpoints with strict=False, so a wrong file would be ignored silently."""
    path = resource.split("local::", 1)[-1]
    state = torch.load(path, map_location="cpu", mmap=True)
    keys = {k[len("module."):] if k.startswith("module.") else k for k in state.get("model", state)}
    missing = [k for k in model.state_dict() if "_extra" not in k and k not in keys]
    if missing:
        raise RuntimeError(f"{len(missing)} RGB-branch keys are missing from {path}, e.g. {missing[:3]}")


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-p", "--pretrained_resource", required=True, help="local::/path/to/checkpoint.pt")
    parser.add_argument("--testmode", required=True, choices=["val", "test_day", "test_night", "test_rainy"])
    parser.add_argument("--max_samples", type=int, default=0, help="evaluate only the first N frames (0 = all)")
    args, unknown = parser.parse_known_args()

    # ms2_teach_nofs is the MS2 config in README.md (bin_centers_type "normed"); the base config does not fit.
    overrides = {"config_version": "ms2_teach_nofs", **parse_unknown(unknown)}
    config = get_config("zoedepth_rgbt", "eval", "ms2thermal", pretrained_resource=args.pretrained_resource,
                        **overrides)
    config.distributed = False
    with contextlib.redirect_stdout(io.StringIO()):  # the model prints every parameter name while building
        model = build_model(config).cuda().eval()
    check_rgb_branch_in_checkpoint(model, args.pretrained_resource)
    print(f"Loaded {args.pretrained_resource}")
    loader = RGBTDepthDataLoader(config, args.testmode, modality="rgbtd").data

    metrics = RunningAverageDict()
    total = min(args.max_samples, len(loader)) if args.max_samples else len(loader)
    n_skipped = 0
    for i, sample in tqdm(enumerate(loader), total=total):
        rgb = sample["rgb_image"].cuda()
        pred = model(rgb, rgb)[0]["metric_depth"]  # [0] = RGB branch
        m = compute_metrics(sample["rgb_depth"], pred, config=config)
        if np.isnan(m["abs_rel"]) or np.isnan(m["a1"]):
            n_skipped += 1
        else:
            metrics.update(m)
        if i + 1 >= total:
            break

    result = {k: round(v, 5) for k, v in metrics.get_value().items()}
    if n_skipped:
        print(f"Skipped {n_skipped} frames with NaN metrics")
    print(f"{args.testmode} (rgb GT): {result}")
    print(" | ".join(result.keys()))
    print(" | ".join(f"{v:.5f}" for v in result.values()))


if __name__ == "__main__":
    main()

"""DrivingStereo (monocular, left camera) loader for zero-shot evaluation.

Layout of the official test set:
    <root>/<half-size|full-size>/left-image/<sequence>/<frame>.jpg (half) or .png (full)
    <root>/<half-size|full-size>/depth-map/<sequence>/<frame>.png

Dataset properties:
    RGB    8-bit, half 881x400 JPEG / full 1762x800 PNG (sequence 2018-10-11 is 879 / 1758 wide)
    Depth  uint16 PNG, metres = value / 256, 0 = no measurement (https://drivingstereo-dataset.github.io/)

The RGB image goes through the same steps as MS2 RGB in ms2thermal.py: RGB order, float [0, 1],
bilinear resize of the whole image to the 640x256 network input. There is no mean/std normalisation
here, because the model applies the ImageNet normalisation itself (PrepForMidas_Dual), as in training.
The depth map stays at its own resolution; upsample the prediction to it when scoring.
"""

import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

SIZE_DIRS = {"half": "half-size", "full": "full-size"}


def list_sequences(root, size="half"):
    image_root = os.path.join(root, SIZE_DIRS[size], "left-image")
    sequences = sorted(d for d in os.listdir(image_root) if os.path.isdir(os.path.join(image_root, d)))
    if not sequences:
        raise FileNotFoundError(f"No sequence folders in {image_root}")
    return sequences


class DrivingStereoDataset(torch.utils.data.Dataset):
    def __init__(self, root, size="half", sequences=None, input_size=(256, 640), min_depth=1e-3, max_depth=80):
        """
        Args:
            root: folder that contains half-size/ and full-size/
            size: "half" or "full"
            sequences: list of sequence folder names (None = all)
            input_size: (height, width) of the image given to the model
            min_depth, max_depth: range of the valid-depth mask in metres
        """
        self.input_h, self.input_w = input_size
        self.min_depth = min_depth
        self.max_depth = max_depth

        base = os.path.join(root, SIZE_DIRS[size])
        self.samples = []
        for seq in sequences or list_sequences(root, size):
            image_dir = os.path.join(base, "left-image", seq)
            images = sorted(glob.glob(os.path.join(image_dir, "*.jpg")) + glob.glob(os.path.join(image_dir, "*.png")))
            if not images:
                raise FileNotFoundError(f"No images in {image_dir}")
            for image_path in images:
                stem = os.path.splitext(os.path.basename(image_path))[0]
                depth_path = os.path.join(base, "depth-map", seq, stem + ".png")
                if not os.path.isfile(depth_path):
                    raise FileNotFoundError(f"No depth map for {image_path}: {depth_path}")
                self.samples.append((seq, image_path, depth_path))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        seq, image_path, depth_path = self.samples[idx]

        rgb = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
        rgb = cv2.resize(rgb, (self.input_w, self.input_h), interpolation=cv2.INTER_LINEAR)

        raw = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint16:
            raise ValueError(f"Expected a uint16 depth PNG: {depth_path}")
        depth = torch.from_numpy(raw.astype(np.float32) / 256.0)[None]  # 1HW, metres

        return {
            "dataset": "drivingstereo",
            "image": torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))),  # 3HW, [0, 1]
            "depth": depth,
            "mask": (depth > self.min_depth) & (depth < self.max_depth),
            "has_valid_depth": True,
            "seq": seq,
            "image_path": image_path,
            "depth_path": depth_path,
        }


def get_drivingstereo_loader(root, size="half", sequences=None, num_workers=4, **dataset_kwargs):
    """Test loader. Batch size is 1 because the depth-map width differs between sequences."""
    dataset = DrivingStereoDataset(root, size, sequences, **dataset_kwargs)
    return torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False, num_workers=num_workers)

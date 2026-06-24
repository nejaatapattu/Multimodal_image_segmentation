import os
import glob
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


class AugmentedKITTIDataset(Dataset):
    """
    Combined dataset mixing real KITTI-360 samples (image + LiDAR + mask)
    with synthetic WGAN samples (image + pseudo-mask + dummy LiDAR).

    Args:
        kitti_dataset   : an instantiated KITTI360Dataset
        synthetic_dir   : folder containing WGAN-generated .png images
        pseudo_mask_dir : folder containing pseudo-label .png files (same filenames)
        synth_ratio     : fraction of the combined dataset that is synthetic
                          e.g. 0.3 means 30% synthetic, 70% real
        seed            : random seed for reproducibility
    """

    def __init__(
        self,
        kitti_dataset,
        synthetic_dir,
        pseudo_mask_dir,
        synth_ratio=0.3,
        seed=42,
    ):
        super().__init__()

        self.kitti = kitti_dataset
        self.num_points = kitti_dataset.num_points
        self.synth_ratio = synth_ratio

        # Build synthetic sample list — only keep pairs where both files exist
        synth_image_paths = sorted(glob.glob(os.path.join(synthetic_dir, "*.png")))
        self.synthetic = []
        for img_path in synth_image_paths:
            mask_path = os.path.join(pseudo_mask_dir, os.path.basename(img_path))
            if os.path.exists(mask_path):
                self.synthetic.append({"image": img_path, "mask": mask_path})

        if len(self.synthetic) == 0:
            raise RuntimeError(
                f"No valid synthetic pairs found. "
                f"Check that {synthetic_dir} and {pseudo_mask_dir} "
                f"contain matching filenames."
            )

        # n synthetic samples to include so the ratio holds
        n_real = len(self.kitti)
        n_synth = int(n_real * synth_ratio / (1 - synth_ratio))
        n_synth = min(n_synth, len(self.synthetic))  # can't exceed what we have

        rng = random.Random(seed)
        sampled_synth = rng.sample(self.synthetic, n_synth)

        # Build: real samples first, then wgan
        # (is_synthetic: bool, index_into_source_list: int)
        self.samples = (
            [(False, i) for i in range(n_real)] +
            [(True,  i) for i in range(len(sampled_synth))]
        )
        self.sampled_synth = sampled_synth

        rng.shuffle(self.samples)

        print(
            f"AugmentedKITTIDataset | "
            f"real={n_real} | synthetic={len(sampled_synth)} | "
            f"total={len(self.samples)} | "
            f"actual_synth_ratio={len(sampled_synth)/len(self.samples):.2f}"
        )

    def __len__(self):
        return len(self.samples)

    def _dummy_lidar(self):
        """
        Returns a (num_points, 3) tensor of random LiDAR-like points.
        We sample from a rough distribution that mimics a Velodyne scan:
        - x (forward): mostly in front of the vehicle
        - y (lateral): spread left and right  
        - z (vertical): mostly below sensor height
        """
        x = np.random.uniform(0, 50, size=(self.num_points,))
        y = np.random.uniform(-20, 20, size=(self.num_points,))
        z = np.random.uniform(-2, 1, size=(self.num_points,))
        points = np.stack([x, y, z], axis=1).astype(np.float32)
        return torch.from_numpy(points)

    def __getitem__(self, idx):
        is_synthetic, source_idx = self.samples[idx]

        if not is_synthetic:
            # Real KITTI sample — returns image, real LiDAR, real mask
            return self.kitti[source_idx]

        # Synthetic sample
        entry = self.sampled_synth[source_idx]

        image = self.kitti._load_image(entry["image"])
        mask  = self.kitti._load_mask(entry["mask"])
        points = self._dummy_lidar()

        return {"image": image, "points": points, "mask": mask}
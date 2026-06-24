import os
import glob
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset


class KITTI360Dataset(Dataset):
    """
    PyTorch dataset loader for KITTI-360 semantic segmentation with RGB + LiDAR.

    Expected folder structure
    -------------------------
    root/
        data_2d_raw/
            2013_05_28_drive_xxxx_sync/
                image_00/
                    data_rect/
                        0000000000.png
                        ...

        data_2d_semantics/
            train/
                2013_05_28_drive_xxxx_sync/
                    image_00/
                        semantic/
                            0000000000.png
                            ...

        data_3d_raw/
            2013_05_28_drive_xxxx_sync/
                velodyne_points/
                    data/
                        0000000000.bin
                        ...

    Returns
    -------
    dict with:
        image  : (3, H, W) float tensor
        points : (N, 3) float tensor
        mask   : (H, W) long tensor
    """

    # KITTI-360 semantic labels follow the Cityscapes-style id/trainId mapping.
    # We convert raw ids to contiguous train ids expected by CrossEntropyLoss.
    ID_TO_TRAIN_ID = {
        7: 0,    # road
        8: 1,    # sidewalk
        11: 2,   # building
        12: 3,   # wall
        13: 4,   # fence
        17: 5,   # pole
        19: 6,   # traffic light
        20: 7,   # traffic sign
        21: 8,   # vegetation
        22: 9,   # terrain
        23: 10,  # sky
        24: 11,  # person
        25: 12,  # rider
        26: 13,  # car
        27: 14,  # truck
        28: 15,  # bus
        31: 16,  # train
        32: 17,  # motorcycle
        33: 18,  # bicycle
    }
    TRAIN_ID_LUT = np.full(256, 255, dtype=np.int64)
    for _raw_id, _train_id in ID_TO_TRAIN_ID.items():
        TRAIN_ID_LUT[_raw_id] = _train_id

    def __init__(
        self,
        root="datasets/KITTI-360",
        split="train",
        num_points=8192,
        max_samples=None,
        sample_fraction=1.0,
        subset_seed=42,
        augmented_image_dir=None,
        augmented_image_prob=0.0,
    ):
        super().__init__()

        self.root = root
        self.split = split
        self.num_points = num_points
        self.max_samples = max_samples
        self.sample_fraction = sample_fraction
        self.subset_seed = subset_seed
        self.augmented_image_dir = augmented_image_dir
        self.augmented_image_prob = augmented_image_prob

        if not (0.0 <= self.augmented_image_prob <= 1.0):
            raise ValueError("augmented_image_prob must be in the interval [0, 1].")
        if self.split != "train":
            self.augmented_image_prob = 0.0

        self.samples = self._build_file_list()

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No samples found for split='{split}' under root='{root}'. "
                "Check your KITTI-360 folder structure."
            )

    def _build_file_list(self):
        """
        Build list of valid (image, lidar, mask) triplets.
        Only keeps frames that have semantic labels.
        """
        samples = []

        # Semantic labels are usually only for labeled frames
        semantic_pattern = os.path.join(
            self.root,
            "data_2d_semantics",
            "train",
            "*",
            "image_00",
            "semantic",
            "*.png",
        )

        mask_paths = sorted(glob.glob(semantic_pattern))

        for mask_path in mask_paths:
            parts = mask_path.split(os.sep)

            # ... / data_2d_semantics / train / DRIVE / image_00 / semantic / FRAME.png
            drive = parts[-4]
            frame = os.path.splitext(parts[-1])[0]

            image_path = os.path.join(
                self.root,
                "data_2d_raw",
                drive,
                "image_00",
                "data_rect",
                f"{frame}.png",
            )

            lidar_path = os.path.join(
                self.root,
                "data_3d_raw",
                drive,
                "velodyne_points",
                "data",
                f"{frame}.bin",
            )

            if os.path.exists(image_path) and os.path.exists(lidar_path):
                samples.append({
                    "image": image_path,
                    "augmented_images": self._find_augmented_images(drive, frame),
                    "lidar": lidar_path,
                    "mask": mask_path,
                })

        # Simple split: use 80/20 split over labeled frames
        # You can replace this later with a more official split if needed.
        random.seed(42)
        random.shuffle(samples)

        split_idx = int(0.8 * len(samples))
        if self.split == "train":
            split_samples = samples[:split_idx]
        elif self.split == "val":
            split_samples = samples[split_idx:]
        else:
            raise ValueError("split must be 'train' or 'val'")

        if not (0 < self.sample_fraction <= 1.0):
            raise ValueError("sample_fraction must be in the interval (0, 1].")

        if self.sample_fraction < 1.0:
            keep = max(1, int(len(split_samples) * self.sample_fraction))
            split_samples = split_samples[:keep]

        if self.max_samples is not None:
            if self.max_samples < 1:
                raise ValueError("max_samples must be >= 1 when provided.")
            split_samples = split_samples[:self.max_samples]

        subset_rng = random.Random(self.subset_seed)
        subset_rng.shuffle(split_samples)
        return split_samples

    def _find_augmented_images(self, drive, frame):
        if self.augmented_image_dir is None:
            return []

        # Supports the flat output from distort_images.py:
        # augmented_output/0000000000_glare.png
        flat_pattern = os.path.join(self.augmented_image_dir, f"{frame}*.png")

        # Also supports a KITTI-style mirrored augmented folder, if you create one later.
        mirrored_pattern = os.path.join(
            self.augmented_image_dir,
            drive,
            "image_00",
            "data_rect",
            f"{frame}*.png",
        )

        return sorted(glob.glob(flat_pattern) + glob.glob(mirrored_pattern))

    def __len__(self):
        return len(self.samples)

    def _load_image(self, path):
        image = Image.open(path).convert("RGB")
        image = np.array(image, dtype=np.float32) / 255.0
        image = torch.from_numpy(image).permute(2, 0, 1)  # (H,W,3) -> (3,H,W)
        return image

    def _load_mask(self, path):
        mask = Image.open(path)
        mask = np.array(mask, dtype=np.int64)

        train_mask = self.TRAIN_ID_LUT[mask]
        mask = torch.from_numpy(train_mask).long()
        return mask

    def _load_points(self, path):
        # KITTI Velodyne files are typically float32 Nx4: x,y,z,intensity
        pts = np.fromfile(path, dtype=np.float32).reshape(-1, 4)
        pts = pts[:, :3]  # only x,y,z for now
        return pts

    def _sample_points(self, points):
        """
        Sample or pad point cloud to fixed num_points.
        """
        n = points.shape[0]

        if n >= self.num_points:
            idx = np.random.choice(n, self.num_points, replace=False)
        else:
            idx = np.random.choice(n, self.num_points, replace=True)

        points = points[idx]
        return torch.from_numpy(points).float()

    def __getitem__(self, idx):
        sample = self.samples[idx]

        image_path = sample["image"]
        augmented_images = sample.get("augmented_images", [])
        if augmented_images and random.random() < self.augmented_image_prob:
            image_path = random.choice(augmented_images)

        image = self._load_image(image_path)
        mask = self._load_mask(sample["mask"])
        points_np = self._load_points(sample["lidar"])
        points = self._sample_points(points_np)

        return {
            "image": image,
            "points": points,
            "mask": mask,
        }

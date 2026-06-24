# 7643-Project

## How to Run

### 1. Set up the environment

On the cluster, we used a local Python `venv` rather than a Conda environment. `module load anaconda3` is only used to provide a working Python interpreter for creating the virtual environment.

```bash
module load anaconda3
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch==2.2.0 torchvision==0.17.0 timm==0.9.16 matplotlib pillow numpy==1.26.4
```

If you already have the environment, activate it with:

```bash
source venv/bin/activate
```

`numpy==1.26.4` is important here because `torch==2.2.0` was not working correctly with NumPy 2.x in this project setup.
### 2. Put the KITTI-360 data in the expected location

The training script loads data from `datasets/KITTI-360` by default. The dataset loader expects this structure:

```text
datasets/KITTI-360/
  data_2d_raw/
    2013_05_28_drive_xxxx_sync/
      image_00/data_rect/*.png
  data_2d_semantics/
    train/
      2013_05_28_drive_xxxx_sync/
        image_00/semantic/*.png
  data_3d_raw/
    2013_05_28_drive_xxxx_sync/
      velodyne_points/data/*.bin
```

This repo includes helper download scripts under `datasets/`:

```bash
bash datasets/download_2d_perspective/download_2d_perspective.sh
bash datasets/download_3d_velodyne.sh
```

### 3. Train locally

From the repo root, run:

```bash
./venv/bin/python train.py
```

This starts training on the `train` split and evaluates on the `val` split after each epoch.

To enable the LiDAR branch and cross-modal fusion, run:

```bash
./venv/bin/python train.py --use-lidar
```

### 4. Run evaluation only

To evaluate a saved checkpoint without training:

```bash
./venv/bin/python train.py --eval-only --checkpoint best_cmffn_kitti360.pth
```

You can replace `best_cmffn_kitti360.pth` with any saved model or training checkpoint path.

To evaluate a LiDAR-enabled checkpoint, include `--use-lidar`:

```bash
./venv/bin/python train.py --eval-only --use-lidar --checkpoint <checkpoint>.pth
```

### 5. Run on SLURM

This repo already includes submit scripts for training and validation:

```bash
sbatch submit_train.slurm
sbatch submit_val.slurm
```

`submit_train.slurm` runs:

```bash
./venv/bin/python train.py
```

`submit_val.slurm` runs:

```bash
./venv/bin/python train.py --eval-only --checkpoint best_cmffn_kitti360.pth
```

### 6. Checkpoints and outputs

Training saves:

- `best_cmffn_kitti360.pth`: weights-only checkpoint for the best validation model
- `latest_cmffn_checkpoint.pth`: full rolling checkpoint with model, optimizer, epoch, and metric history
- `best_cmffn_checkpoint.pth`: full checkpoint for the best validation model

Evaluation/training also saves:

- `per_class_iou_final.png`: final per-class IoU plot
- `miou_vs_epoch.png`: validation mIoU vs epoch curve

## Model Architecture

The model implements a cross-modal filtering fusion network (CMFFN) inspired by: https://www.sciencedirect.com/science/article/pii/S0921889024002847?ref=pdf_download&fr=RR-2&rr=9d9c172e2aced6c0 (Zhang et al., Robotics and Autonomous Systems 186, 2025).

The architecture consists of a encoder-decoder structure. It takes both RGB images and LiDAR pointclouds as input.

### Encoder
The encoder consistes of dual stream branches with 4 stages of modal feautre extraction branches and 4 cross-modal fusion stages in series.
The RGB pipeline follows a pyramid feature extraction structure. It uses the SefFormer backbone structure from: 
The pointcloud feature extraction pipeline employes decreasing point cloud quatification.

### Decoder

### Datasets 
RGB images = Perspective Images for Train & Val (128G)

Semantic segmentation labels = Semantics of Left Perspective Camera (1.8G)

Lidar = Raw Velodyne Scans (119G)

## Evaluation

Because this project is training a 19-class semantic segmentation model, the most useful evaluation metrics are segmentation metrics rather than detection metrics like mAP.

- Mean Intersection over Union (mIoU): primary metric for semantic segmentation; averages overlap quality across all classes.
- Per-class IoU: shows which categories are doing well or poorly, which matters on imbalanced datasets like KITTI-360.
- Pixel Accuracy: percentage of correctly classified pixels overall.
- Mean Class Accuracy (mAcc): averages per-class accuracy so large classes do not dominate the score.
- Frequency-Weighted IoU (fwIoU): IoU weighted by class frequency for a dataset-level view.

Suggested image text:

We evaluate this semantic segmentation model using Mean Intersection over Union (mIoU), Per-class IoU, Pixel Accuracy, Mean Class Accuracy (mAcc), and Frequency-Weighted IoU (fwIoU). These metrics measure overall overlap quality, class-balanced performance, and dataset-level segmentation accuracy.

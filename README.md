# Multimodal Image Segmentation

Cross-modal semantic segmentation on KITTI-360 using RGB images and optional LiDAR point clouds. The main model is a CMFFN-style encoder-decoder network with RGB feature extraction, point-cloud feature extraction, cross-modal fusion, and a SegFormer-style decoder for 19-class semantic segmentation.

## Repository Contents

```text
.
|-- train.py                         # Training, validation, metrics, and checkpointing
|-- models/                          # CMFFN encoder, RGB/LiDAR encoders, fusion block, decoder
|-- datasets/kitti360_dataset.py      # KITTI-360 RGB + LiDAR + semantic label loader
|-- distort_images.py                 # Optional image distortion/occlusion augmentation generator
|-- WGAN.py                           # WGAN-GP experiment for synthetic image generation
|-- Example Distortions/              # Example augmented images
|-- submit_train.slurm                # SLURM training job
|-- submit_val.slurm                  # SLURM evaluation job
|-- download_data.sh                  # KITTI-360 image download helper
`-- datasets/download_*               # Additional KITTI-360 download helpers
```

## Environment

The project was developed with Python 3.11, PyTorch 2.2.0, and torchvision 0.17.0. On the cluster, we used a local virtual environment; `module load anaconda3` was only used to provide a Python interpreter.

```bash
module load anaconda3
python -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install torch==2.2.0 torchvision==0.17.0 timm==0.9.16 matplotlib pillow numpy==1.26.4
```

`numpy==1.26.4` is recommended because this setup was tested with PyTorch 2.2.0 and NumPy 1.x.

You can also start from the included Conda environment file:

```bash
conda env create -f environment.yml
conda activate 7643-project
```

If you use `distort_images.py`, install its extra dependencies:

```bash
pip install opencv-python albumentations imagecorruptions
```

## Dataset

The training script expects KITTI-360 under `datasets/KITTI-360` by default.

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

The loader keeps frames that have RGB images, semantic masks, and Velodyne files. It maps KITTI-360/Cityscapes-style semantic IDs into 19 training classes and uses an 80/20 split over the labeled frames.

Download helper scripts are included:

```bash
bash datasets/download_2d_perspective/download_2d_perspective.sh
bash datasets/download_3d_velodyne.sh
```

Semantic labels must also be available under `datasets/KITTI-360/data_2d_semantics/train`.

## Training

Run RGB-only training:

```bash
./venv/bin/python train.py
```

Run RGB + LiDAR training with cross-modal fusion:

```bash
./venv/bin/python train.py --use-lidar
```

Useful options:

```bash
./venv/bin/python train.py \
  --use-lidar \
  --epochs 40 \
  --batch-size 1 \
  --grad-accum-steps 2 \
  --num-workers 8 \
  --amp \
  --log-every 50 \
  --val-every 5 \
  --save-every 2
```

Resume from a full training checkpoint:

```bash
./venv/bin/python train.py --use-lidar --resume-from latest_cmffn_checkpoint.pth
```

## Evaluation

Evaluate a saved model or full training checkpoint:

```bash
./venv/bin/python train.py --eval-only --checkpoint best_cmffn_kitti360.pth
```

For LiDAR-enabled checkpoints, include `--use-lidar`:

```bash
./venv/bin/python train.py --eval-only --use-lidar --checkpoint <checkpoint>.pth
```

Evaluation reports validation loss, mIoU, pixel accuracy, mean class accuracy, and frequency-weighted IoU. It also writes `per_class_iou_final.png`.

## SLURM

Training and validation job scripts are included:

```bash
sbatch submit_train.slurm
sbatch submit_val.slurm
```

`submit_train.slurm` trains the LiDAR-enabled model with mixed precision, gradient accumulation, optional augmented images, and automatic resume from `cmffn_checkpoint_epoch_030.pth` or `latest_cmffn_checkpoint.pth` if either file exists.

## Augmented Images

`distort_images.py` can generate camera-corruption variants such as random blocks, edge occlusion, dirt spots, blur, and glare.

```bash
export KITTI360_DATASET=datasets/KITTI-360
./venv/bin/python distort_images.py
```

This writes images to `augmented_output/`. Use them during training with:

```bash
./venv/bin/python train.py \
  --use-lidar \
  --augmented-image-dir augmented_output \
  --augmented-image-prob 1.0
```

The dataset loader supports either flat augmented filenames like `augmented_output/0000000000_glare.png` or a mirrored KITTI-style directory structure.

## Checkpoints and Outputs

Training writes:

- `best_cmffn_kitti360.pth`: weights-only checkpoint for the best validation model
- `best_cmffn_checkpoint.pth`: full checkpoint for the best validation model
- `latest_cmffn_checkpoint.pth`: rolling full checkpoint with model, optimizer, scaler, epoch, and metric history
- `cmffn_checkpoint_epoch_XXX.pth`: numbered checkpoints based on `--save-every`

Training/evaluation also writes:

- `per_class_iou_final.png`: per-class IoU bar chart
- `miou_vs_epoch.png`: validation mIoU curve after training

Large `.pth` files are configured for Git LFS. The checkpoint files are not included in this GitHub repository because the local folder only contained LFS pointer files, not the actual model-weight objects.

## Model

The model is inspired by CMFFN: cross-modal filtering fusion for RGB and LiDAR semantic segmentation. The implemented pipeline is:

1. RGB encoder extracts multi-scale image features.
2. Point-cloud encoder samples fixed-size LiDAR point sets and projects them into feature stages.
3. CMSSF fusion blocks combine RGB and LiDAR features when `--use-lidar` is enabled.
4. A SegFormer-style decoder upsamples fused features into 19 semantic classes.

The implementation uses cross-entropy loss with ignore index `255`, AdamW optimization, polynomial learning-rate decay, optional CUDA AMP, and KITTI-360 semantic label remapping.

## Metrics

Because this is semantic segmentation, evaluation focuses on segmentation metrics:

- Mean Intersection over Union (mIoU)
- Per-class IoU
- Pixel Accuracy
- Mean Class Accuracy (mAcc)
- Frequency-Weighted IoU (fwIoU)

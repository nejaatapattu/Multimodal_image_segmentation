#!/bin/bash
#SBATCH -J cmffn-train
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:h100:1
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -p ice-gpu
#SBATCH -o slurm-train-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=natapattu3@gatech.edu
cd "$SLURM_SUBMIT_DIR"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

RESUME_ARGS=""
if [ -f cmffn_checkpoint_epoch_030.pth ]; then
  RESUME_ARGS="--resume-from cmffn_checkpoint_epoch_030.pth"
elif [ -f latest_cmffn_checkpoint.pth ]; then
  RESUME_ARGS="--resume-from latest_cmffn_checkpoint.pth"
fi

./venv/bin/python train.py \
  --use-lidar \
  --epochs 40 \
  --batch-size 1 \
  --grad-accum-steps 2 \
  --num-workers 8 \
  --persistent-workers \
  --prefetch-factor 4 \
  --amp \
  --log-every 50 \
  --augmented-image-dir augmented_output \
  --augmented-image-prob 1.0 \
  --train-fraction 0.5 \
  --val-fraction 1.0 \
  --val-every 5 \
  --save-every 2 \
  $RESUME_ARGS

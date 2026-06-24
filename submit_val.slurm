#!/bin/bash
#SBATCH -J cmffn-train
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 12:00:00
#SBATCH -p coc-gpu
#SBATCH -o slurm-train-%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=natapattu3@gatech.edu

cd "$SLURM_SUBMIT_DIR"
./venv/bin/python train.py --eval-only --checkpoint best_cmffn_kitti360.pth


#!/bin/bash

#SBATCH --job-name=TrainWGAN5
#SBATCH --nodes=1 --ntasks-per-node=1 --cpus-per-task=4 --mem=16G --gres=gpu:V100:1
#SBATCH --time=16:00:00
#SBATCH --output=./logs/task5.out
#SBATCH --mail-type=NONE

cd $HOME/7643-Project || exit

module load cuda/12.9.1
source .venv/bin/activate
python -c "import torch;print(torch.__version__)"
srun python WGAN.py --checkpoint_dir checkpoints5 --samples_dir samples5 --model_filepath checkpoints5/wgan_gp_epoch_40.pth

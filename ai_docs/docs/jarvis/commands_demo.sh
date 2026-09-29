#!/bin/bash

# ============================================================
# 1. Slurm Resource Configuration
# ============================================================

# Job name
#SBATCH --job-name=gpu_demo

# GPU partition
#SBATCH --partition=gpu-h100

# Request 1 compute node
#SBATCH --nodes=1

# Run 1 task
#SBATCH --ntasks=1

# Allocate 64 CPU cores to the task
#SBATCH --cpus-per-task=64

# Request 2 GPUs
#SBATCH --gres=gpu:2

# Maximum runtime: 1 hour
#SBATCH --time=01:00:00

# Standard output file
#SBATCH --output=slurm-%j.out

# Standard error file
#SBATCH --error=slurm-%j.err

# Optional: email notifications
#SBATCH --mail-user=your_email@stevens.edu
#SBATCH --mail-type=BEGIN,END,FAIL


# ============================================================
# 2. Set Up the Software Environment
# ============================================================

# Load CUDA
module load cuda/12.1

# Activate your Python virtual environment
source ~/myenv/bin/activate


# ============================================================
# 3. Move to the Project Directory
# ============================================================

# Change this to the directory containing main.py
cd ~/your_project


# ============================================================
# 4. Run the Program
# ============================================================

# Launch the Python program using the resources allocated by Slurm
srun python main.py
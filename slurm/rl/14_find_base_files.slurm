#!/bin/bash
#SBATCH --job-name=rl-14-base-files
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=logs/rl_14_base_files_%j.out
# CPU only. Which test and dev captions belong to files the base model was trained on? (src/find_base_files.py)
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "on $SLURMD_NODENAME at $(date)"
OMP_NUM_THREADS=1 python3 src/find_base_files.py score --src data/midicaps/lmd_full --workers 22 --threads 24 --out runs/membership.json.gz
python3 src/find_base_files.py decide runs/membership.json.gz
echo "done at $(date)"

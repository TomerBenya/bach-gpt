#!/bin/bash
#SBATCH --job-name=rl-18-probe
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=logs/rl_18_probe_%j.out
# CPU only. Where on its way into our model does a caption lose its key? See src/probe_key.py
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=24
python3 src/probe_key.py "$@"

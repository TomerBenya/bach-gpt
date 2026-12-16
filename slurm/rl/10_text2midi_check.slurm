#!/bin/bash
#SBATCH --job-name=rl-10-t2m-check
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=01:30:00
#SBATCH --output=logs/rl_10_t2m_check_%j.out
# CPU only. Is our Text2midi runner identical to the authors' code, and which attention windows fit real music?
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=24
python3 src/check_text2midi.py --midi-root data/midicaps

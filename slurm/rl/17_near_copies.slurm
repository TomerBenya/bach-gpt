#!/bin/bash
#SBATCH --job-name=rl-17-copies
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=logs/rl_17_copies_%j.out
# CPU only. Near-copies in MidiCaps, and the second signal for the base model's training files.
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
echo "on $SLURMD_NODENAME at $(date)"
[ -f runs/near_copies.npz ] || python3 src/near_copies.py --src data/midicaps/lmd_full --workers 23 --out runs/near_copies.npz
python3 src/find_base_files.py match runs/membership.json.gz --src data/midicaps/lmd_full --workers 22 --threads 24
echo "done at $(date)"

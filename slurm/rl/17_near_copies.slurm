#!/bin/bash
#SBATCH --job-name=rl-17-copies
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=logs/rl_17_copies_%j.out
# CPU only, 3 minutes. Near-copies in MidiCaps; make_splits.py uses them to drop versions of training songs.
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "on $SLURMD_NODENAME at $(date)"
python3 src/near_copies.py --src data/midicaps/lmd_full --workers 23 --out runs/near_copies.npz
echo "done at $(date)"

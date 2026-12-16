#!/bin/bash
#SBATCH --job-name=rl-cpu
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=01:00:00
#SBATCH --output=logs/rl_cpu_%j.out
# Run one command on a CPU node:
#   sbatch --account=<ACCOUNT> --job-name=<name> slurm/rl/cpu.slurm python3 src/probe_key.py
#   sbatch --account=<ACCOUNT> --job-name=<name> slurm/rl/cpu.slurm python3 src/transpose.py --data runs/dpo_data/samples.pt --out runs/dpo_data_inkey
# Processes use one thread each; pass THREADS=24 in front of sbatch for a command that is one process.
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=${THREADS:-1}
echo "on $SLURMD_NODENAME at $(date): $*"
"$@"
echo "finished at $(date)"

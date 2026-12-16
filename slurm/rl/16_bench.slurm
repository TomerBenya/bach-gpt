#!/bin/bash
#SBATCH --job-name=rl-16-bench
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=00:30:00
#SBATCH --output=logs/rl_16_bench_%j.out
# Seconds per part of a GRPO iteration and sampler/trainer consistency on the A100 (src/bench_rl.py),
# then 1, 2, 3 and 4 runs sharing the GPU.
source slurm/rl/_env.sh
OMP_NUM_THREADS=1 python3 src/bench_rl.py --prompts $PROMPTS --reward-workers 11 --out runs/bench.json
KS="1 2 3 4" MPS=1 bash slurm/rl/11_throughput.slurm

#!/bin/bash
#SBATCH --job-name=rl-11-throughput
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=60G
#SBATCH --time=00:40:00
#SBATCH --output=logs/rl_11_throughput_%j.out
# How many GRPO runs fit on one A100 before they slow each other down? Timing only: the runs are thrown away.
# KS="2 3 4" MPS=1 sbatch ... : other counts, with NVIDIA's multi-process service
source slurm/rl/_env.sh
T=$(mktemp -d)
[ "${MPS:-0}" = 1 ] && start_mps
for k in ${KS:-1 2 4}; do
  export GPU_MEM_FRACTION=$(python3 -c "print(round(0.97 / $k, 3))")
  w=$(( 12 / k - 1 )); [ $w -lt 2 ] && w=2
  nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > $T/smi_$k & smi=$!
  for j in $(seq $k); do
    OMP_NUM_THREADS=1 python3 src/rl_grpo.py --prompts $PROMPTS --reward-workers $w --lr 1e-5 --iters 25 --prompts-per-iter 16 \
      --group 8 --eval-every 1000 --save-every 1000 --seed $j --out $T/k${k}_$j > $T/out_${k}_$j 2>&1 &
    pids[$j]=$!
  done
  for j in $(seq $k); do wait ${pids[$j]} || { echo "run $k/$j failed"; tail -5 $T/out_${k}_$j; }; done
  kill $smi
  python3 - $T $k <<'PY'
import json, os, sys, numpy as np
T, k = sys.argv[1], int(sys.argv[2])
s = []
for j in range(1, k + 1):
    r = [json.loads(l) for l in open(f"{T}/k{k}_{j}/log.jsonl")]
    it = {x["iter"]: x["elapsed_s"] for x in r if "train_reward" in x}
    s.append((it[25] - it[5]) / 20)                     # skip the warm-up
smi = np.array([[float(v) for v in l.split(",")] for l in open(f"{T}/smi_{k}") if l.count(",") == 1])
print(f"THROUGHPUT {k} parallel{' with MPS' if os.environ.get('CUDA_MPS_PIPE_DIRECTORY') else ''}: {np.mean(s):.2f} s/iteration each, {k / np.mean(s) * 128 * 60:.0f} rollouts/min in total, "
      f"GPU-h per 500-iteration run {500 * np.mean(s) / 3600 / k:.2f}, GPU util {np.mean(smi[len(smi)//2:, 0]):.0f}%, peak memory {smi[:, 1].max() / 1024:.1f} GB")
PY
done
rm -rf $T

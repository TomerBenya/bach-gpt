#!/bin/bash
#SBATCH --job-name=rl-pack
#SBATCH --partition=c12m85-a100-1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=80G
#SBATCH --time=06:00:00
#SBATCH --output=logs/rl_pack_%j.out
# Run the lines of a command file on one A100, K at a time:
#   sbatch --account=<ACCOUNT> --job-name=<name> slurm/rl/pack.slurm <file> <K>
# Each line is "<run name> <command ...>". A finished run leaves runs/.done/<run name> and is skipped if the
# job is submitted again, so a job that was cut short can simply be resubmitted.
source slurm/rl/_env.sh
LIST=$1; K=${2:-3}
if [ "$K" -gt 1 ]; then                # share the GPU; every run may use 1/K of its memory
  start_mps
  export GPU_MEM_FRACTION=$(python3 -c "print(round(0.97 / $K, 3))")
fi
export PROMPTS OMP_NUM_THREADS=1 W=$(( SLURM_CPUS_PER_TASK / K > 2 ? SLURM_CPUS_PER_TASK / K - 1 : 2 ))
mkdir -p runs/.done logs/runs
one() {                              # $1 = the whole line
  name=${1%% *}; cmd=${1#* }
  [ -f "runs/.done/$name" ] && { echo "$(date +%T) $name: already done"; return 0; }
  t0=$(date +%s); echo "$(date +%T) $name: start"
  if bash -c "set -e; $cmd" > "logs/runs/$name.log" 2>&1; then
    touch "runs/.done/$name"; echo "$(date +%T) $name: done in $(( $(date +%s) - t0 )) s"
  else
    echo "$(date +%T) $name: FAILED after $(( $(date +%s) - t0 )) s"; tail -5 "logs/runs/$name.log"
  fi
}
export -f one
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 10 > "/tmp/smi_$SLURM_JOB_ID" & SMI=$!
grep -vE '^\s*(#|$)' "$LIST" | tr '\n' '\0' | xargs -0 -P "$K" -n 1 bash -c 'one "$1"' _
kill $SMI
awk -F, '{u+=$1; if ($2>m) m=$2} END {printf "GPU: mean utilisation %.0f%%, peak memory %.1f GB\n", u/NR, m/1024}' "/tmp/smi_$SLURM_JOB_ID"
echo "finished at $(date)"

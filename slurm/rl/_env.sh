# Shared environment for the RL jobs. Sourced by every slurm/rl/*.slurm file.
# Override ROOT if your checkout lives elsewhere:  ROOT=/scratch/$USER/bach-gpt sbatch ...
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1            # compute nodes: use the cache filled by 00_setup_login.sh
export TRANSFORMERS_OFFLINE=1
ROOT=${ROOT:-/scratch/$USER/bach-gpt}
cd "$ROOT" || { echo "no checkout at $ROOT"; exit 1; }
if   [ -f "$ROOT/.venv/bin/activate" ]; then source "$ROOT/.venv/bin/activate"
elif [ -f "$ROOT/venv/bin/activate" ];  then source "$ROOT/venv/bin/activate"
else echo "WARNING: no venv under $ROOT; using default python" >&2; fi
mkdir -p logs runs

if [ -z "${PROMPTS:-}" ]; then
  if [ -f data/midicaps_prompts.jsonl ]; then PROMPTS=data/midicaps_prompts.jsonl; else PROMPTS=data/midicaps_train.json; fi
fi
COMMON="--prompts $PROMPTS --reward-workers ${SLURM_CPUS_PER_TASK:-8}"

echo "Job $SLURM_JOB_ID ${SLURM_ARRAY_TASK_ID:+task $SLURM_ARRAY_TASK_ID} on $SLURMD_NODENAME at $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

# Let several processes use the GPU at the same time instead of taking turns (NVIDIA multi-process service).
start_mps() {
  export CUDA_MPS_PIPE_DIRECTORY=/tmp/mps-$USER-$SLURM_JOB_ID CUDA_MPS_LOG_DIRECTORY=/tmp/mps-log-$USER-$SLURM_JOB_ID
  mkdir -p "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"
  if command -v nvidia-cuda-mps-control > /dev/null && nvidia-cuda-mps-control -d; then
    trap stop_mps EXIT
    echo "MPS on"
  else
    unset CUDA_MPS_PIPE_DIRECTORY CUDA_MPS_LOG_DIRECTORY
    echo "MPS not available: runs take turns on the GPU"
  fi
}
stop_mps() { echo quit | nvidia-cuda-mps-control > /dev/null 2>&1; }

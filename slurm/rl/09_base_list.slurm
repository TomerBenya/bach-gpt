#!/bin/bash
#SBATCH --job-name=rl-09-base-list
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=02:00:00
#SBATCH --output=logs/rl_09_base_list_%j.out
# CPU only. Extract MidiCaps, repeat the draw of the base model's 10k training files and check it
# against the validation loss stored in the base checkpoint (see src/rebuild_base_list.py).
# Needs data/midicaps/midicaps.tar.gz (huggingface.co/datasets/amaai-lab/MidiCaps).
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
echo "on $SLURMD_NODENAME at $(date)"; nproc; free -g | head -2

if [ ! -f data/midicaps/EXTRACTED ]; then
  # 16 folders (0..f), 8 tar processes: the network file system is slow per file, not per byte
  printf '%s\n' "0 1" "2 3" "4 5" "6 7" "8 9" "a b" "c d" "e f" | xargs -P 8 -L 1 bash -c \
    'tar xzf data/midicaps/midicaps.tar.gz -C data/midicaps "lmd_full/$0" "lmd_full/$1"'
  touch data/midicaps/EXTRACTED
fi
echo "extracted at $(date): $(find data/midicaps/lmd_full -name '*.mid' | wc -l) files"

python3 src/rebuild_base_list.py draw --src data/midicaps/lmd_full --out data/base_files_10k.txt
python3 src/rebuild_base_list.py draw --src data/midicaps/lmd_full --out data/base_files_10k_control.txt --ordered
export OMP_NUM_THREADS=22
python3 src/rebuild_base_list.py verify --src data/midicaps/lmd_full --list data/base_files_10k.txt \
  --workers 22 --out runs/base_list_check.json
echo "done at $(date)"

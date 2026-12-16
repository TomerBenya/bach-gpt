#!/bin/bash
#SBATCH --job-name=rl-13-score
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=24
#SBATCH --time=06:00:00
#SBATCH --output=logs/rl_13_score_%j.out
# CPU only. Score systems from their MIDI files with one shared pipeline:
#   AUDIO=1 sbatch --account=<ACCOUNT> slurm/rl/13_score.slurm runs/eval_a runs/eval_b ...
# AUDIO=1 also renders the pieces and computes CLAP and FAD (slower). REAL=1 first exports real MidiCaps pieces:
# the test captions' own files (upper reference) and 2,000 other official test files (reference set for FAD).
# INDEP=1 also runs the second key detector and our own CLAP (rl_independent_eval.py), which need no GPU either.
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
source .venv/bin/activate
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=1
PER=${PER:-4}
echo "on $SLURMD_NODENAME at $(date)"
RUNS=("$@")
if [ "${REAL:-0}" = 1 ]; then
  python3 src/export_midi.py --ground-truth data/midicaps --split test --out runs/real_test
  python3 src/export_midi.py --ground-truth data/midicaps --split reference --n 2000 --out runs/real_reference
  RUNS+=(runs/real_test)
fi
NEED=()
for r in "$@"; do [ "$r/midi.zip" -nt "$r/samples.pt" ] || NEED+=("$r"); done
[ ${#NEED[@]} -gt 0 ] && python3 src/export_midi.py "${NEED[@]}" --per-prompt "$PER" --workers 20
ext/mir/bin/python src/protocol_eval.py "${RUNS[@]}" --workers 23
[ "${INDEP:-0}" = 1 ] && OMP_NUM_THREADS=16 python3 src/rl_independent_eval.py --drop splits/test_leaked.txt --workers 20 "${RUNS[@]}"
if [ "${AUDIO:-0}" = 1 ]; then
  A=("${RUNS[@]}"); [ "${REAL:-0}" = 1 ] && A+=(runs/real_reference)
  python3 src/audio_eval.py embed "${A[@]}" --procs 6 --threads 4
  if [ -f runs/real_reference/audio_emb.npz ]; then
    OMP_NUM_THREADS=8 python3 src/audio_eval.py score "${RUNS[@]}" --reference runs/real_reference --drop splits/test_leaked.txt
  else echo "the reference set is not embedded yet (REAL=1): run 'audio_eval.py score' later"; fi
fi
echo "finished at $(date)"

#!/bin/bash
#SBATCH --job-name=rl-12-eval-env
#SBATCH --partition=n2c48m24
#SBATCH --cpus-per-task=4
#SBATCH --time=00:40:00
#SBATCH --output=logs/rl_12_eval_env_%j.out
# One-off setup for scoring (batch nodes have internet):
#   ext/mir   Python 3.10 with music21 9.1.0, the version MidiCaps was labelled with (it needs Python >= 3.10)
#   ext/audio FluidSynth for rendering
# and the caption file with the tempo and time-signature columns.
set -euo pipefail
cd "${ROOT:-/scratch/$USER/bach-gpt}"
MAMBA=${MAMBA:-/scratch/$USER/miniforge3/bin/mamba}
export CONDA_PKGS_DIRS=/tmp/$USER-pkgs PIP_CACHE_DIR=/tmp/$USER-pip
[ -x ext/audio/bin/fluidsynth ] || $MAMBA create -y -q -p ext/audio -c conda-forge fluidsynth | tail -3
[ -x ext/mir/bin/python ] || $MAMBA create -y -q -p ext/mir -c conda-forge python=3.10 pip | tail -3
ext/mir/bin/python -m pip install -q "music21==9.1.0" "mido==1.3.2" "numpy==1.26.4" "pretty_midi==0.2.10" "setuptools<81"
ext/mir/bin/python -c "import music21, mido, pretty_midi, numpy; print('music21', music21.__version__, 'numpy', numpy.__version__)"
rm -rf /tmp/$USER-pkgs /tmp/$USER-pip

python3 src/prep_prompts.py data/midicaps_train.json data/midicaps_prompts.new
head -c 600 data/midicaps_prompts.new; echo
mv data/midicaps_prompts.new data/midicaps_prompts.jsonl        # atomic: running jobs keep the file they opened
echo "SETUP OK"

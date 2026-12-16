#!/bin/bash
# Writes the run lists of the Text2midi test (Phase 4) for pack.slurm. 32 captions x 8 pieces per iteration: sampling takes
# 34 s for 128 and for 256 pieces, so the larger batch is almost free. KL weight, group size and clipping as for our own model.
cd "$(dirname "$0")"
RUN='python3 src/rl_t2m.py --prompts $PROMPTS --reward-workers $W --prompts-per-iter 32 --group 8 --minibatches 4 --amp --micro 8 --iters 250'

# 1. Learning rate, seed 0: 40 iterations each, then pause. The best one is continued in the next list.
for lr in 1e-5 2e-5 4e-5; do
  echo "t2m_pilot_lr$lr $RUN --lr $lr --seed 0 --eval-every 20 --save-every 20 --pause-after 40 --out runs/t2m_grpo_lr${lr}_s0"
done > t2m_pilot.txt

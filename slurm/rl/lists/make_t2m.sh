#!/bin/bash
# Writes the run lists of the Text2midi test (Phase 4) for pack.slurm. 32 captions x 8 pieces per iteration: sampling takes
# 34 s for 128 and for 256 pieces, so the larger batch is almost free. KL weight, group size and clipping as for our own model.
cd "$(dirname "$0")"
RUN='python3 src/rl_t2m.py --prompts $PROMPTS --reward-workers $W --prompts-per-iter 32 --group 8 --minibatches 4 --amp --micro 8 --iters 250'

# 1. Learning rate, seed 0: 40 iterations each with whole pieces (2,000 tokens), then pause.
for lr in 1e-5 2e-5 4e-5; do
  echo "t2m_pilot_lr$lr $RUN --lr $lr --seed 0 --eval-every 20 --save-every 20 --pause-after 40 --out runs/t2m_grpo_lr${lr}_s0"
done > t2m_pilot.txt

# 2. Three seeds at the best learning rate, each from the public model, then the test captions. Training pieces have 1,024 tokens
#    instead of 2,000: half the price, and on dev their score agrees well with that of the whole piece (r = 0.70 within a caption;
#    at 512 tokens 0.40). Every evaluation uses whole pieces.
LR=2e-5; ITERS=300
EVAL='python3 src/text2midi.py --n 8 --batch 256 --temperature 1.0 --workers $W'
{
  # a short trial of the evaluation with a paused pilot, so that a mistake shows up now and not after the training
  echo "t2m_eval_trial $EVAL --split dev --n-prompts 32 --policy-ckpt runs/t2m_grpo_lr${LR}_s0/state.pt --out runs/t2m_eval_trial"
  for s in 0 1 2; do
    n=t2m_grpo_s$s
    echo "$n ${RUN/--iters 250/--iters $ITERS} --max-len 1024 --lr $LR --seed $s --eval-every 50 --save-every 25 --out runs/$n && $EVAL --split test --policy-ckpt runs/$n/policy_final.pt --out runs/eval_$n"
  done
  # the public model at the same temperature (Phase 1 ran it at 0.9, its best setting on dev)
  echo "t2m_test_T1 $EVAL --split test --out runs/t2m_test_T1"
} > t2m_final.txt

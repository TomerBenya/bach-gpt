#!/bin/bash
# Writes the Phase 1 run lists for pack.slurm. $PROMPTS and $W (reward workers) are filled in by pack.slurm.
cd "$(dirname "$0")"
C='--prompts $PROMPTS --reward-workers $W'
DATA=runs/dpo_data/samples.pt
DEV="--split dev --n 8 --batch 256 --save-midi 0"
TEST="--split test --n 16 --batch 256 --save-midi 8"
# train a model, then score it: <run name> <script + args> <eval split args> <eval dir prefix>
line() { echo "$1 python3 src/$2 $C --out runs/$1 && python3 src/rl_generate.py $C $3 --policy-ckpt runs/$1/policy_final.pt --out runs/$4$1"; }

# 1. Offline methods: choose the settings on dev, seed 0 only
{
  for lr in 5e-6 1e-5 2e-5; do for b in 0.1 0.5; do
    n=tune_dpo_lr${lr}_b$b; line $n "rl_dpo.py --data $DATA --loss dpo --beta $b --lr $lr --seed 0" "$DEV" dev_; done; done
  for b in 0.01 0.03 0.1; do
    n=tune_ipo_b$b; line $n "rl_dpo.py --data $DATA --loss ipo --beta $b --lr 1e-5 --seed 0" "$DEV" dev_; done
  for al in 0.001 0.005 0.02; do
    n=tune_rdpo_a$al; line $n "rl_dpo.py --data $DATA --loss rdpo --beta 0.1 --alpha $al --lr 1e-5 --seed 0" "$DEV" dev_; done
  for lr in 1e-5 3e-5 1e-4; do for m in 0.5 0.75; do
    n=tune_bc_lr${lr}_m$m; line $n "rl_bc.py --data $DATA --lr $lr --min-reward $m --seed 0" "$DEV" dev_; done; done
} > tune_offline.txt

# 2. GRPO family: main setting fixed (lr 1e-5, 16 captions x 8, 500 iterations), one change each, 3 seeds
G="rl_grpo.py --lr 1e-5 --iters 500 --prompts-per-iter 16 --group 8 --eval-every 50 --save-every 500"
for s in 0 1 2; do
  {
    line p1_grpo_s$s        "$G --seed $s" "$TEST" eval_
    line p1_drgrpo_s$s      "$G --adv-norm none --seed $s" "$TEST" eval_
    line p1_grpo_nogate_s$s "$G --reward-mode no_gate --seed $s" "$TEST" eval_
    line p1_grpo_kl0_s$s    "$G --kl-beta 0 --seed $s" "$TEST" eval_
    line p1_grpo_kl01_s$s   "$G --kl-beta 0.1 --seed $s" "$TEST" eval_
  } > grpo_s$s.txt
done
wc -l *.txt

#!/bin/bash
# Writes the Phase 1 run lists for pack.slurm (3 runs at a time). pack.slurm fills in $PROMPTS and $W (reward workers).
cd "$(dirname "$0")"
C='--prompts $PROMPTS --reward-workers $W'
DATA=runs/dpo_data/samples.pt
DEV="--split dev --n 8 --batch 256 --save-midi 0"
TEST="--split test --n 16 --batch 256 --save-midi 8"
# train a model, then sample from it: <run name> <script + args> <eval args> <prefix of the eval folder>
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

# 1b. The best DPO beta, IPO beta, R-DPO alpha and cloning threshold were at the edge of that grid: go further
{
  for lr in 1e-5 2e-5; do n=tune_dpo_lr${lr}_b0.03; line $n "rl_dpo.py --data $DATA --loss dpo --beta 0.03 --lr $lr --seed 0" "$DEV" dev_; done
  for b in 0.003 0.005; do n=tune_ipo_b$b; line $n "rl_dpo.py --data $DATA --loss ipo --beta $b --lr 1e-5 --seed 0" "$DEV" dev_; done
  for al in 0.05 0.1 0.2; do n=tune_rdpo_a$al; line $n "rl_dpo.py --data $DATA --loss rdpo --beta 0.1 --alpha $al --lr 1e-5 --seed 0" "$DEV" dev_; done
  for lr in 1e-5 3e-5; do n=tune_bc_lr${lr}_m0.9; line $n "rl_bc.py --data $DATA --lr $lr --min-reward 0.9 --seed 0" "$DEV" dev_; done
} > tune_offline2.txt

# 1c. DPO and IPO were best at the smallest beta again
{
  for b in 0.01 0.003; do n=tune_dpo_lr1e-5_b$b; line $n "rl_dpo.py --data $DATA --loss dpo --beta $b --lr 1e-5 --seed 0" "$DEV" dev_; done
  for b in 0.001 0.0003; do n=tune_ipo_b$b; line $n "rl_dpo.py --data $DATA --loss ipo --beta $b --lr 1e-5 --seed 0" "$DEV" dev_; done
  for al in 0.01 0.02; do n=tune_rdpo_b0.03_a$al; line $n "rl_dpo.py --data $DATA --loss rdpo --beta 0.03 --alpha $al --lr 1e-5 --seed 0" "$DEV" dev_; done
} > tune_offline3.txt

# 2. GRPO family: main setting fixed (lr 1e-5, 16 captions x 8, 500 iterations), one change each, 3 seeds per list
G="rl_grpo.py --lr 1e-5 --iters 500 --prompts-per-iter 16 --group 8 --eval-every 50 --save-every 500"
variant() { for s in 0 1 2; do line $1_s$s "$G $2 --seed $s" "$TEST" eval_; done > $1.txt; }
variant p1_grpo        ""
variant p1_drgrpo      "--adv-norm none"
variant p1_grpo_nogate "--reward-mode no_gate"
variant p1_grpo_kl0    "--kl-beta 0"
variant p1_grpo_kl01   "--kl-beta 0.1"
# Dr. GRPO's raw advantages are about 3.5 times smaller, so the same KL weight holds it back (it levels off at a KL of
# 0.047 instead of 0.154). Same balance as in GRPO:
variant p1_drgrpo_kl006 "--adv-norm none --kl-beta 0.006"
wc -l *.txt

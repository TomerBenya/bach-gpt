#!/bin/bash
# Writes the Phase 2 run lists for pack.slurm. Everything here uses the corrected sampler (see rl_policy.py), dev captions only.
cd "$(dirname "$0")"
C='--prompts $PROMPTS --reward-workers $W'
DEV="--split dev --n 16 --batch 256 --save-midi 0"
GRPO="rl_grpo.py --lr 1e-5 --iters 500 --prompts-per-iter 16 --group 8 --eval-every 100 --eval-captions 256 --save-every 1000"
# train, then sample the dev captions: <run name> <script + args>
line() { echo "$1 python3 src/$2 $C --out runs/$1 && python3 src/rl_generate.py $C $DEV --policy-ckpt runs/$1/policy_final.pt --out runs/dev_$1"; }

# 0. New reference points: the base model and Phase 1's GRPO policies with the corrected sampler, GRPO trained with it (3 seeds),
#    and new base samples of 10,000 training captions for cloning and DPO (transpose.py moves them into the right key afterwards)
{
  echo "p2_base_dev python3 src/rl_generate.py $C $DEV --out runs/p2_base_dev"
  for s in 0 1 2; do echo "p2_old_grpo_s$s python3 src/rl_generate.py $C $DEV --policy-ckpt runs/p1_grpo_s$s/policy_final.pt --out runs/p2_old_grpo_dev_s$s"; done
  for s in 0 1 2; do line p2_grpo_s$s "$GRPO --seed $s"; done
  echo "p2_data python3 src/rl_generate.py $C --split train --n-prompts 10000 --n 8 --batch 256 --save-midi 0 --seed 1 --out runs/p2_data"
} > p2_start.txt

# 1. One change at a time, 2 seeds each, same number of samples as p2_grpo
{
  for s in 0 1; do
    line p2_hard_s$s  "$GRPO --hard 1 --seed $s"                        # captions in keys the policy misses come more often
    line p2_exact_s$s "$GRPO --reward-mode exact_key --seed $s"         # no half credit for the wrong mode
    line p2_both_s$s  "$GRPO --hard 1 --reward-mode exact_key --seed $s"
  done
} > p2_changes.txt

# 2. Cloning on samples moved into the caption's key: sbatch cpu.slurm python3 src/transpose.py --data runs/p2_data/samples.pt --out runs/p2_data_inkey
{
  for top in 1 4; do for lr in 3e-5 1e-4; do
    line p2_clone_top${top}_lr$lr "rl_bc.py --data runs/p2_data_inkey/samples.pt --min-reward 0.75 --top $top --lr $lr --epochs 3 --eval-captions 256 --seed 0"
  done; done
  line p2_clone_plain "rl_bc.py --data runs/p2_data/samples.pt --min-reward 0.75 --lr 3e-5 --epochs 3 --eval-captions 256 --seed 0"   # without moving
} > p2_clone.txt

# 3. GRPO's own settings, which were never tuned on the cluster. One seed, same number of pieces as p2_grpo_s0 (the reference).
T="rl_grpo.py --iters 500 --eval-every 100 --eval-captions 256 --save-every 1000 --seed 0"
B="--prompts-per-iter 16 --group 8"
{
  line p2_t_lr2e-5       "$T $B --lr 2e-5"
  line p2_t_lr4e-5       "$T $B --lr 4e-5"
  line p2_t_lr8e-5       "$T $B --lr 8e-5"
  line p2_t_kl01         "$T $B --lr 1e-5 --kl-beta 0.01"
  line p2_t_lr2e-5_decay "$T $B --lr 2e-5 --lr-end 0.1"
  line p2_t_lr4e-5_decay "$T $B --lr 4e-5 --lr-end 0.1"
} > p2_tune_a.txt
{
  line p2_t_lr1e-5_e2    "$T $B --lr 1e-5 --epochs 2"            # passes over the pieces of an iteration
  line p2_t_lr2e-5_e2    "$T $B --lr 2e-5 --epochs 2"
  line p2_t_lr2e-5_e4    "$T $B --lr 2e-5 --epochs 4"
  line p2_t_lr4e-5_e2    "$T $B --lr 4e-5 --epochs 2"
  line p2_t_g16          "$T --prompts-per-iter 8 --group 16 --lr 1e-5"     # fewer captions, larger groups
  line p2_t_g4           "$T --prompts-per-iter 32 --group 4 --lr 1e-5"     # more captions, smaller groups
} > p2_tune_b.txt

# 4. Plan items with the reference settings (lr 1e-5, 16 x 8, 500 iterations), so that p2_grpo_s0..2 is the comparison.
#    a) projector trained along with the policy
#    b) one round of expert iteration: samples of a trained policy, its best pieces cloned back into it
{
  echo "p2_ei_data python3 src/rl_generate.py $C --split train --n-prompts 10000 --n 8 --batch 256 --save-midi 0 --seed 2 --policy-ckpt runs/p2_grpo_s0/policy_final.pt --out runs/p2_ei_data"
  for s in 0 1; do line p2_prefix_plr1e-5_s$s "$GRPO --train-prefix --prefix-lr 1e-5 --seed $s"; done
  line p2_prefix_plr3e-5_s0 "$GRPO --train-prefix --prefix-lr 3e-5 --seed 0"
} > p2_more.txt
# after: sbatch cpu.slurm python3 src/transpose.py --data runs/p2_ei_data/samples.pt --out runs/p2_ei_data_inkey
EI="--init-ckpt runs/p2_grpo_s0/policy_final.pt --min-reward 0.9 --top 1 --epochs 2 --eval-captions 256 --seed 0"
{
  for lr in 1e-5 3e-5; do
    line p2_ei_plain_lr$lr "rl_bc.py --data runs/p2_ei_data/samples.pt $EI --lr $lr"
    line p2_ei_inkey_lr$lr "rl_bc.py --data runs/p2_ei_data_inkey/samples.pt $EI --lr $lr"
  done
} > p2_ei_clone.txt

# 5. Final numbers on the test captions with the corrected sampler: base model and the reference GRPO (3 seeds).
#    Scoring afterwards: AUDIO=1 INDEP=1 sbatch 13_score.slurm runs/eval_p2_...
TEST="--split test --n 16 --batch 256 --save-midi 8"
{
  echo "eval_p2_base python3 src/rl_generate.py $C $TEST --out runs/eval_p2_base"
  for s in 0 1 2; do echo "eval_p2_grpo_s$s python3 src/rl_generate.py $C $TEST --policy-ckpt runs/p2_grpo_s$s/policy_final.pt --out runs/eval_p2_grpo_s$s"; done
} > p2_test.txt
wc -l p2_*.txt

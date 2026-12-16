# RL log

Newest entry last. Every run gets its job id, config, GPU-hours, result and what it means; negative results stay in.
GPU-hours are job run time from `sacct`. Budget: 300 A100 GPU-hours; stop and report at 240.

| Phase | GPU-hours | Running total |
|---|---|---|
| Before 2026-12-16 | 6.4 | 6.4 |
| Phase 0 | 0 | 6.4 |

Slurm's own usage counter for the account reads 7.5 GPU-hours for the same jobs, so plan with a margin of about 20%.

## Before this log (2026-12-02 to 2026-12-03)

All on account `csci_ga_3033_135_2026fa`, one A100 per job. Evaluation: the first 128 held-out captions x 8 samples, T=1,
unless stated. These runs used the old train split (see "Splits" below).

| Job | Run | Config | GPU-h | Reward | Exact key | Inst. F1 | Valid | Entropy |
|---|---|---|---|---|---|---|---|---|
| 54570_0 | `grpo_s0` | GRPO, lr 2e-6, 32x8, 600 it. | 1.53 | 0.74 (in-training eval, 64 captions x 4) | | | | |
| 54569 | `dpo_data` | base samples, 10k train captions x 8 | 0.51 | | | | | |
| 54767_1 | `grpo_main_s1` | GRPO, lr 1e-5, 16x8, 500 it. | 0.85 | 0.749 | 67.6% | 0.757 | 98.7% | 2.88 |
| 54767_2 | `grpo_main_s2` | same, seed 2 | 0.83 | 0.733 | 63.9% | 0.759 | 99.5% | 2.94 |
| 55102 | `sweep_*` | decoding check: base T=1 / T=0.9 | 0.07 | 0.288 / 0.248 | 12.6 / 17.8% | 0.539 / 0.519 | 74.7 / 56.2% | 2.96 / 2.16 |
| 55102 | `sweep_*` | decoding check: `grpo_main_s1` T=1 / T=0.9 | (same job) | 0.749 / 0.732 | 67.6 / 69.2% | 0.757 / 0.748 | 98.7 / 96.5% | 2.88 / 2.49 |
| 55103_0 | `grpo_prefix_plr1e-5_s1` | main config + projector trained, lr 1e-5 | 0.84 | 0.752 | 67.7% | 0.763 | 98.7% | 2.86 |
| 55103_2 | `grpo_prefix_plr1e-5_s2` | same, seed 2 | 0.83 | 0.768 | 70.3% | 0.761 | 99.1% | 2.83 |
| 55103_1 | `grpo_prefix_plr1e-4_s1` | projector lr 1e-4 | 0.83 | 0.742 | 67.7% | 0.737 | 98.4% | 2.82 |
| 55103_3 | projector lr 1e-4, seed 2 | | 0 | held, then cancelled by the system; never ran | | | | |

- 55010 is an earlier run of the decoding check (0.07 GPU-h). 52514 to 52516 failed within 3 seconds.
- The full baseline (`01_baseline`, 512 captions x 16) has **never run**: job 54568 was cancelled by the system before it
  started. Phase 1 has to produce it.
- Laptop runs (base, DPO, Dr. GRPO, GRPO seed 0, no-gate) are in the table in `RL_NEXT.md`.

## 2026-12-16: Phase 0, reconnect and audit (0 GPU-hours)

**Access.** The saved sign-in works. Cluster data and the three published checkpoints match the Mac's copies (MD5).

**Accounts.**

| Account | GPU jobs accepted? | Cap | Left |
|---|---|---|---|
| `csci_ga_3033_125-2026fa` (class account in the plan) | no, Tomer is still not on it | | |
| `csci_ga_3033_135_2026fa` (used so far) | yes | 300 GPU-h | 292 |
| `csci_ga_3033-2026fa` (new since the plan; also used for other work) | yes | 300 GPU-h | 251 and falling |

Checked with `sbatch --test-only`. Slurm shows no expiry date for any of them. The spring account
`csci_ga_3033_131-2026sp` is still attached in December, so accounts are not removed the day a term ends, but that is no
guarantee.

**Projector training (`07_prefix`): no clear gain.** Differences are paired by caption; brackets are 95% bootstrap
intervals over the 128 captions and do not include seed-to-seed variation.

| Comparison with the frozen projector, same seed | Reward | Exact key |
|---|---|---|
| projector lr 1e-5, seeds 1 and 2 pooled | +0.019 [+0.005, +0.033] | +3.3 pts [+0.4, +6.2] |
| projector lr 1e-5, seed 1 | +0.002 [-0.018, +0.023] | +0.1 pts |
| projector lr 1e-5, seed 2 | +0.035 [+0.014, +0.055] | +6.4 pts |
| projector lr 1e-4, seed 1 | -0.007 [-0.029, +0.016] | +0.1 pts; instrument F1 drops by 0.020 |
| for scale: frozen seed 1 minus frozen seed 2 | +0.016 [-0.004, +0.037] | +3.7 pts |

The whole gain at 1e-5 comes from one seed and is about the size of the difference between two seeds of the same config.
All runs still level off near 0.75, so the frozen projector is not what holds the reward at 0.75. Not worth more than a
3-seed check on dev in Phase 2.

**Correction: the base model was trained on 10k files, not 50k.** The CLAP and projector checkpoints store
`captions_jsonl: data/midicaps_10k.jsonl` and `results/compound_10k_v2`, and the base checkpoint has that run's
architecture (d_model 768, 8 layers, 57M). So the recipe to start from in Phase 3 is `slurm/compound_10k_v2_*.slurm`.
The 50k recipe has a smaller model (d_model 512, 6 layers).

**Leakage audit: open, blocked on one file.** Earlier jobs were meant to exclude the base model's training files from the
test captions, but skipped it silently because the list was not there. No evaluation so far was filtered.
- The list (`data/midicaps_10k.jsonl`) is only in Prajanya's private scratch folder. It is not in git or on Hugging Face,
  and it cannot be recreated from the seed (the sample was drawn from an unsorted file listing).
- Expected size: about 30 of the 512 test captions (95%: at most 41), and 8 of the 128 used so far (at most 13).
- Worst case for the results so far: if the 13 captions with the largest gains were all leaked, GRPO's reward gain over the
  base model would be 0.44 instead of 0.46 (seed 1) and 0.42 instead of 0.45 (seed 2). The conclusion does not depend on it.

**Splits (`splits/`, `src/make_splits.py`).** Now frozen files in the repo instead of being drawn at run time.
- `test`: the same 512 captions as before. Leaked files will be dropped, not replaced, because a redraw would pull in
  captions the existing RL models trained on.
- `dev`: 256 captions from outside MidiCaps' official test set. In-training evaluation now uses dev; it used the first 64
  test captions before.
- `train`: 142,653 captions. Two things are removed compared with before: the 15,358 official MidiCaps test rows, which
  the papers we compare with hold out, and rows whose caption text also appears in dev or test (30 of the 512 test
  captions had an exact copy in the old train split).
- **Both dev and test are marked PROVISIONAL** until the 10k list arrives, and loading them prints a warning. To finish:
  `python src/make_splits.py --base-list <list>`. Any format works: the jsonl or a plain list of file names.

**Consequences for Phase 1.**
- Existing RL checkpoints trained on the old split, which includes the new dev captions (each main run drew about 5% of all
  train captions). Retrain the main GRPO seeds on the new split (about 2.5 GPU-h) so every row of the final table matches.
- `runs/dpo_data` was sampled from the old train split: filter it against the new one before building pairs.
- The comparison in `RL_NEXT.md` is not like for like: DPO saw 6,400 rollouts and 98 updates, Dr. GRPO ran 300 iterations,
  GRPO 64,000 rollouts and 500 iterations. Phase 1 should match the budgets.
- The caption-retrieval check uses the same CLAP model that conditions the policy. It is independent of the reward, but not
  of the model. LAION-CLAP on rendered audio, already planned, is the stronger check.
- The learning rate was picked by looking at the first 128 test captions. Report the other 384 separately as well.

**Code.** The end-to-end test failed on the Mac because its fake model sits on the CPU while the script picked the Mac's
GPU; the test now pins the CPU.

**Check on the cluster.** CPU job 80567 (`00b_prep`, no GPU): the model loads, the split sizes match the Mac's, 51 tests
pass.

**Cluster note.** Jupyter sessions are cancelled by the system after 31 to 41 minutes in 40 of 42 cases, whatever time was
requested. Batch jobs are not affected.

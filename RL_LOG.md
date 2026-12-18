# RL log

Newest entry last. Every run gets its job id, config, GPU-hours, result and what it means; negative results stay in.
GPU-hours are job run time from `sacct`. Budget: 300 A100 GPU-hours; stop and report at 240.

| Phase | GPU-hours | Running total |
|---|---|---|
| Before 2026-12-16 | 6.4 | 6.4 |
| Phase 0 | 0 | 6.4 |
| Phase 1 | 10.5 | 16.9 |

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

## 2026-12-16: Phase 1 setup

**Decisions by Tomer.** Any Burst account may be used, so the 20 GPU-hour check-in from the plan no longer applies. The
branch now lives on `TomerBenya/bach-gpt` (the original repo; Prajanya-g/bach-gpt is a fork of it). Prajanya cannot run or
send anything, so the training-file list has to be recovered without him.

**Faster RL code, same maths.** Each iteration spent most of its time waiting: seven separate draws per step that each
made the CPU wait for the GPU, an attention cache that was copied at every step, and hand-written attention.

| 128 rollouts per iteration, one A100 | s per iteration | GPU-h per 500-iteration run |
|---|---|---|
| old code (job 80683) | 5.70 | 0.79 |
| old code, 2 runs sharing the GPU | 10.52 each | 0.73 |
| new sampler and attention (job 80710) | 3.60 | 0.50 |
| + TF32 matrix products | 2.35 | 0.33 |
| + 3 runs sharing the GPU through NVIDIA MPS | 4.70 each | **0.22** |

- Checks: the new sampler matches the full forward pass to 1e-5 and draws from the right distribution; on a toy task it
  learns as well as the old one (+0.026 against +0.027, 6 seeds). On the A100, the log-probability recorded while sampling
  and the one the trainer computes differ by at most 0.013 per step (mean 0.0005), far below the clip range of 0.2.
- All Phase 1 runs use the new code, so they are compared with each other and not with the December 3 runs.

**Scoring, one pipeline for every system (`export_midi.py`, `protocol_eval.py`, `audio_eval.py`, `compare.py`).**
- Key, tempo and meter are read from the MIDI files with music21 9.1.0 through the same calls MidiCaps used. On the 512
  real test pieces this reproduces MidiCaps' labels **100%** of the time (key, tempo and meter), so CK, CKD, TB and TBT mean
  the same here as in the papers.
- Our own verifier on the same real pieces: reward **0.866**, exact key 97.7%, instrument F1 0.816 (the caption only lists
  the top five instruments), valid 96.9%. That is the reference for what the reward gives real music.
- A model that always writes 120 BPM gets TB 40.1 and TBT 66.8 on our captions, and always writing 4/4 gets 82.2% of the
  meters. Until Phase 3 our tempo and meter columns are these constants. The published scores are no higher (Text2midi 39.7
  and 65.8, InferAlign 39.4 and 62.6), so as published they show no tempo control.
  **Correction after running Text2midi ourselves:** with the attention blocks it was trained with, it does follow tempo and
  meter (TB 64.8, TBT 89.0, meter 95.3%). On these two attributes it is clearly ahead of us until Phase 3.

**Leakage audit: closed. The base model's training list is recovered, and it is exact.**
- How it was found: two models were trained on the same lost folder (57M and 19M), and the larger one memorised more of it.
  So for a training file the gap between their losses is much lower than usual (`find_base_files.py`, CPU job 80702). The
  files that stood out all came from the first five folders in `train.json` and never from MidiCaps' test rows. So the
  folder had held only the first 50,000 non-test rows. Repeating the draw on those (seed 42, order of Burst's file system)
  gave a list with 98% of the 113 clearly seen files and none of the 2,414 clearly unseen ones.
- Proof (CPU job 80732): tokenizing that list and repeating the training run's split gives a validation loss of
  **2.49196381** over 12,118 chunks. The checkpoint stores 2.49196381 (difference 4e-9). The earlier wrong draw gave 3.30.
- **No test caption's own file was in the training data.** But MidiCaps is full of versions of the same song under
  different names: 41.9% of its files have a near-copy (`near_copies.py`: at least half of the 12-note melody fragments in
  common). 45 of our 512 test pieces are near-copies of a training file. They are dropped, which leaves **467 test captions**
  (`splits/test.txt`; the dropped ones are in `splits/test_leaked.txt`). 20 of the 256 dev captions were replaced.
- Independent check with the loss test, which knows nothing about names or near-copies (pieces with 3 or more windows): it
  judges 94% of the files on the recovered list as seen, 71% of the dropped test pieces, **0.5% of the 467 kept ones** and
  0.9% of dev.
- The splits are now final (`splits/PROVISIONAL` is gone) and the list is in the repo (`splits/base_files_10k.txt`).
- December results without those captions: GRPO 0.751 and 0.731 (before: 0.749 and 0.733), base 0.288 (0.288). No
  conclusion changes.
- **Worth reporting in the paper:** 40.7% of MidiCaps' official test pieces have a near-copy among its official training
  pieces, so every system trained on all of MidiCaps, Text2midi included, has seen versions of them. We report the 290 test
  captions without any near-copy in MidiCaps (`splits/test_no_copies.txt`) as a separate column.

**Base model, 512 test captions x 16 (job 80682, 0.13 GPU-h).** Before dropping the 45 near-copies. CK and CKD: 4 samples
per caption.

| Decoding | Reward | Exact key | Inst. F1 | Valid | Entropy | CK | CKD | Best-of-8 | Best-of-16 |
|---|---|---|---|---|---|---|---|---|---|
| T=1 | 0.294 | 14.6% | 0.558 | 73.7% | 2.96 | 14.6 | 21.2 | 0.671 | 0.767 |
| T=0.9, top-k 30, top-p 0.95 | 0.254 | 17.2% | 0.536 | 57.2% | 2.20 | 17.6 | 24.7 | 0.669 | 0.769 |

**Text2midi runner (`text2midi.py`, CPU job 80693).** It reproduces the authors' code and weights exactly (largest logit
difference 0.0; 0.00002 with caching).
- Their attention code splits the sequence into 8 consecutive blocks instead of 8 heads. In training the blocks were about
  256 tokens long; in the released generation code they are an eighth of what has been written so far, so a new piece starts
  almost without memory. On real dev pieces the released layout predicts the opening much worse (loss at token 16: 2.50
  against 1.17; at token 192: 1.18 against 0.55).
- We run both: "released" is what a user of the public code gets, "trained" uses the block length of training. We compare
  against the stronger one.
- Settings chosen on 128 dev captions (job 80704, GPU; the released layout cannot be cached and costs 10.8 s per piece, so
  it got 1 sample per caption and the trained one 4):

| Blocks | T | Reward | Exact key | Inst. F1 | Valid | Entropy |
|---|---|---|---|---|---|---|
| as trained | 0.9 | **0.531** | 41.9% | 0.629 | 94.9% | 2.57 |
| as trained | 1.0 | 0.521 | 39.0% | 0.609 | 97.8% | 2.72 |
| as released | 0.9 | 0.467 | 37.5% | 0.571 | 92.2% | 2.66 |
| as released | 1.0 | 0.495 | 36.7% | 0.572 | 97.7% | |

  Dev captions are in Text2midi's training data, so these numbers only serve to choose its settings. Running it with the
  blocks it was trained with makes it better, not worse, so the comparison is fair to it.

## 2026-12-16: Phase 1 runs

All on account `csci_ga_3033_135_2026fa`, three runs sharing one A100. Test = 467 captions x 16 samples, T=1, 384 steps.
± is the standard deviation between training seeds; brackets are 95% intervals over captions, paired where it is a
difference.

**GRPO and its variants** (lr 1e-5, 16 captions x 8 samples, 500 iterations = 64,000 rollouts, 3 seeds each).

| Job | Run | Change | GPU-h | Reward | Exact key | Inst. F1 | Valid | Entropy | KL to base |
|---|---|---|---|---|---|---|---|---|---|
| 80682 | `base_eval_t1` | no training | 0.13 | 0.297 | 14.7% | 0.561 | 73.8% | 2.96 | 0 |
| 80743 | `p1_grpo_s*` | main setting, KL weight 0.02 | 0.77 | **0.731 ± 0.019** | 62.6 ± 2.4% | 0.763 ± 0.020 | 98.9 ± 0.4% | 2.88 | 59 |
| 80744 | `p1_drgrpo_s*` | raw advantages (Dr. GRPO) | 0.76 | 0.587 ± 0.006 | 43.6 ± 0.9% | 0.681 ± 0.005 | 97.0 ± 0.3% | 3.01 | 17 |
| 80745 | `p1_grpo_nogate_s*` | reward without the validity gate | 0.76 | 0.655 ± 0.050 | 64.9 ± 1.5% | 0.771 ± 0.007 | 87.2 ± 6.4% | 2.89 | 53 |

- **The validity gate does its job.** Without it the model gains 2.3 points of exact key [+1.1, +3.4] and loses 11.6 points
  of validity [-12.6, -10.7], with large differences between seeds (80%, 88%, 93%).
- **Dr. GRPO stalls because of the KL penalty, not because of its advantages alone.** Raw advantages are about 3.5 times smaller
  than normalised ones while the KL weight stays at 0.02, so training levels off at a KL of 0.047 per step instead of 0.154
  (dev reward 0.60 against 0.78). With the weight scaled to match (0.006), it reaches almost the same reward as GRPO at two
  thirds of the distance to the base model (next table).
- GRPO's dev reward still rises slowly at 500 iterations: 0.748 at 200, 0.758 at 300, 0.777 at 400, 0.779 at 500.

**KL weight** (3 seeds each).

| Job | Run | KL weight | GPU-h | Reward | Exact key | Inst. F1 | Valid | Entropy | Distinct pitches | KL to base |
|---|---|---|---|---|---|---|---|---|---|---|
| 80788 | `p1_grpo_kl01_s*` | 0.1 | 0.77 | 0.545 ± 0.008 | 38.1 ± 0.9% | 0.669 ± 0.005 | 95.6 ± 0.9% | 3.03 | 38 | 15 |
| 80743 | `p1_grpo_s*` | 0.02 | 0.77 | 0.731 ± 0.019 | 62.6 ± 2.4% | 0.763 ± 0.020 | 98.9 ± 0.4% | 2.88 | 37 | 59 |
| 80787 | `p1_grpo_kl0_s*` | 0 | 0.76 | 0.825 ± 0.001 | 72.3 ± 0.9% | 0.853 ± 0.003 | 99.8 ± 0.1% | **2.43** | **27** | 356 |
| 80789 | `p1_drgrpo_kl006_s*` | 0.006, raw advantages | 0.76 | 0.704 ± 0.010 | 61.7 ± 1.0% | 0.727 ± 0.009 | 98.8 ± 0.9% | 2.91 | 36 | 38 |

- **Without the penalty the reward is highest and the music gets poorer.** Pitch-class entropy falls from 2.96 to 2.43 bits (real
  pieces: 2.84) and a piece uses 27 different pitches instead of 37. Best-of-8 is no better than with the penalty (0.903 against
  0.908), so the samples of one caption have become alike. By the plan's rule this does not count as better.
- The KL weight is the main control: it trades reward against distance from the base model. Values between 0 and 0.02, together
  with something that protects variety, are the first thing to try in Phase 2.

**Against Text2midi on the same captions** (job 80726, its stronger setting, 8 samples per caption).

| | Reward | Exact key | Inst. F1 | Valid | Entropy | Length |
|---|---|---|---|---|---|---|
| Text2midi (272M) | 0.502 | 38.5% | 0.632 | 91.9% | 2.53 | 44 s |
| GRPO (57M), 3 seeds | 0.731 ± 0.019 | 62.6 ± 2.4% | 0.763 ± 0.020 | 98.9 ± 0.4% | 2.88 | 25 s |
| difference | +0.229 [+0.214, +0.244] | +24.2 [+21.6, +26.8] | +0.131 [+0.118, +0.144] | +7.0 [+5.7, +8.4] | | |

- The lead is the same on the 351 captions nobody tuned on (+0.227 [+0.209, +0.244]) and on the 290 whose song has no
  near-copy in MidiCaps (+0.236 [+0.216, +0.256]). Text2midi does not score better on songs it has seen versions of
  (-0.003 [-0.036, +0.032]).
- Run exactly as its public code does it ("released" blocks, job 80796, 1.37 GPU-h, 1 sample per caption, T=1), Text2midi gets
  reward 0.426, exact key 26.3%, instrument F1 0.543, valid 95.1%. We compare against the stronger mode.
- GRPO was trained on this reward and Text2midi was not, so the checks the reward never saw matter more (next table).

**Checks the reward never saw** (4 samples per caption; jobs 80711, 80804 to 80808 on CPU, 80814 on GPU, 0.06 GPU-h). CK is the
papers' key score with music21. "Second detector" finds the key with other profiles (Krumhansl-Kessler) than the reward.
LAION-CLAP and FAD are measured on rendered audio (first 40 s), FAD against 2,000 other real test pieces; lower is better.

| | CK | Key, second detector | LAION-CLAP | FAD (VGGish) | FAD (CLAP) | Tempo (TB) | Meter | Length |
|---|---|---|---|---|---|---|---|---|
| Real pieces | 100 | 69.2% | 0.423 | 0.12 | 0.010 | 100% | 100% | 189 s |
| Base model | 14.6 | 13.3% | 0.293 | 1.59 | 0.269 | 39.9% (constant) | 81.6% (constant) | 15 s |
| GRPO, 3 seeds | **63.7 ± 1.7** | **48.4 ± 0.8%** | 0.345 ± 0.002 | 1.53 ± 0.14 | 0.240 ± 0.017 | 39.9% (constant) | 81.6% (constant) | 25 s |
| GRPO without KL penalty | 72.7 ± 1.1 | 52.3 ± 7.4% | 0.345 ± 0.007 | **2.52 ± 0.37** | 0.252 ± 0.010 | constant | constant | 33 s |
| Dr. GRPO, matched KL | 61.8 ± 1.0 | 50.4 ± 1.3% | 0.345 ± 0.004 | 1.56 ± 0.18 | 0.236 ± 0.003 | constant | constant | 23 s |
| Text2midi | 39.0 | 37.0% | 0.334 | **0.63** | **0.065** | **64.7%** | **95.3%** | 44 s |
| GRPO minus Text2midi | +24.7 [+21.5, +27.9] | +11.3 [+7.9, +14.6] | +0.012 [+0.005, +0.019] | +0.90 | +0.175 | -24.8 [-30.0, -19.7] | -13.8 [-16.9, -10.8] | |

- **GRPO follows the caption's key better by both detectors, but the lead halves with the second one** (+11 points instead of
  +24). The paper has to report both. Most of the shrinkage comes from the second detector itself: it agrees with the caption on
  only 69% of the real pieces, so it shrinks every difference. How often it confirms a piece the first detector calls correct:

  | Real pieces | Real, cut to 384 steps | Text2midi | R-DPO | Dr. GRPO, matched KL | GRPO | GRPO without KL penalty |
  |---|---|---|---|---|---|---|
  | 69.2% | 71.7% | 72.5% | 69.6% | 70.1% | 66.8% | 66.4% |

  GRPO is 4.9 points below real music of the same length [-10.3, +1.0], so **at most a small part of the gain is fitted to the key
  finder in the reward.** (An earlier version of this entry claimed more than that without having checked it.)
- **Text2midi sounds much closer to real music** (FAD 0.63 against 1.53) and follows tempo and meter, which our tokenizer cannot
  express. GRPO neither causes nor repairs this: the base model starts at 1.59.
- GRPO does not pay for its gain with sound: LAION-CLAP goes up by 0.05 over the base model and FAD stays level.
- **Dropping the KL penalty does:** FAD rises from 1.53 to 2.52. That confirms the entropy finding above with a measure nobody
  optimised.
- **Where the FAD gap comes from.** Real test pieces sent through our tokenizer and back show the best this setup could sound
  (job 80816, CPU). FAD over the first 20 s compares systems at equal length (job 80826, from the saved embeddings):

  | | FAD, up to 40 s | FAD, first 20 s | LAION-CLAP |
  |---|---|---|---|
  | Real pieces | 0.12 | 0.12 | 0.423 |
  | Text2midi | 0.63 | **0.41** | 0.334 |
  | Real pieces through our tokenizer | 0.65 | 0.60 | 0.393 |
  | ... and cut to 384 steps | 1.22 | 0.77 | 0.345 |
  | Base model | 1.59 | 1.17 | 0.293 |
  | GRPO, 3 seeds | 1.53 ± 0.14 | 1.22 ± 0.13 | 0.345 ± 0.002 |
  | GRPO without KL penalty | 2.52 ± 0.37 | 2.44 ± 0.22 | 0.345 ± 0.007 |

  At equal length about half of our distance to real music is the tokenizer (0.12 to 0.60), and most of the rest is the model
  (0.77 to 1.22). Text2midi already sounds better than our tokenizer allows. **No RL on the current setup can beat it on sound;
  that needs the new tokenizer and base model of Phase 3, or RL on Text2midi itself (Phase 4).**
- **A fairer ceiling for the key:** real pieces sent through our tokenizer and cut to 384 steps, the length we generate, match
  their own caption's key 65.7% of the time and get a reward of 0.678 (uncut: 93.8% and 0.854). GRPO's 62.6% and 0.731 are
  already about there, so longer pieces are worth more than a higher key score at this length (job 80816).

**Offline methods, settings chosen on dev** (job 80742, 0.79 GPU-h; training data: 10,000 captions x 8 base samples; seed 0; 256
dev captions x 8). The base model gets 0.309 in the in-training check (first 64 dev captions x 4).

| Method | Dev reward by setting |
|---|---|
| DPO, lr 5e-6 / 1e-5 / 2e-5 | beta 0.1: 0.532 / **0.558** / 0.553; beta 0.5: 0.485 / 0.489 / 0.503 |
| IPO, lr 1e-5 | beta 0.01: **0.544**; 0.03: 0.427; 0.1: 0.329 |
| R-DPO, lr 1e-5, beta 0.1 | alpha 0.001: 0.555; 0.005: 0.553; 0.02: **0.589** |
| Behaviour cloning, lr 1e-5 / 3e-5 / 1e-4 | min. reward 0.5: 0.368 / 0.389 / 0.366; 0.75: 0.382 / **0.412** / 0.347 |

The best beta, alpha and threshold sit at the edge of this grid, so two more rounds extended it (jobs 80786 and 80800):

| Method | Dev reward by setting (lr 1e-5 unless stated) |
|---|---|
| DPO | beta 0.03: 0.601 (lr 2e-5: 0.597); 0.01: 0.631; 0.003: **0.642** |
| IPO | beta 0.005: 0.597; 0.003: 0.631; 0.001: **0.659**; 0.0003: 0.615 |
| R-DPO | beta 0.1, alpha 0.05 / 0.1 / 0.2: 0.599 / 0.551 / 0.376; beta 0.03, alpha 0.01 / 0.02: 0.626 / **0.639** |
| Behaviour cloning | min. reward 0.9, lr 1e-5 / 3e-5: 0.391 / 0.397 |

A last round doubled the training to 4 epochs (job 80810, 0.28 GPU-h): DPO beta 0.003 **0.662**, IPO beta 0.001 0.654 (2 epochs:
**0.659**), R-DPO beta 0.03, alpha 0.02 **0.662**. The best setting of each method went to the final runs. That makes 36 tuning
runs for the offline methods (1.80 GPU-h in all). GRPO got none in this phase. Its learning rate was picked in December by looking
at the first 128 test captions, so the comparison below is repeated on the 351 captions nobody tuned on.

- The textbook beta of 0.1 costs DPO 0.08 reward and IPO 0.33 (2 epochs each). A small beta hardly ever stops pushing a
  pair apart. Probably that helps here because the pairs are ranked by a verifier and contain no label noise; we did not test this.

**Offline methods on the test captions** (3 seeds each; same 467 captions x 16 samples as above).

| Job | Run | GPU-h | Reward | Exact key | Inst. F1 | Valid | Entropy | KL to base |
|---|---|---|---|---|---|---|---|---|
| 80811 | `p1_bc_s*`, cloning of the best base samples | 0.14 | 0.402 ± 0.013 | 23.3 ± 0.7% | 0.622 ± 0.006 | 84.0 ± 2.1% | 3.00 | 20 |
| 80817 | `p1_dpo_s*` | 0.32 | 0.626 ± 0.015 | 44.1 ± 3.8% | 0.728 ± 0.014 | 99.8 ± 0.2% | 2.94 | 110 |
| 80818 | `p1_ipo_s*` | 0.21 | 0.621 ± 0.015 | 43.9 ± 2.1% | 0.717 ± 0.011 | 100.0 ± 0.0% | 3.01 | 51 |
| 80819 | `p1_rdpo_s*` | 0.32 | 0.659 ± 0.005 | 49.3 ± 0.8% | 0.739 ± 0.005 | 100.0 ± 0.1% | 2.95 | 76 |
| 80789 | `p1_drgrpo_kl006_s*`, from above | 0.76 | 0.704 ± 0.010 | 61.7 ± 1.0% | 0.727 ± 0.009 | 98.8 ± 0.9% | 2.91 | 38 |
| 80743 | `p1_grpo_s*`, from above | 0.77 | **0.731 ± 0.019** | 62.6 ± 2.4% | 0.763 ± 0.020 | 98.9 ± 0.4% | 2.88 | 59 |

Checks the reward never saw (audio: CPU jobs 80815, 80821 to 80823; second key detector: job 80825, 0.05 GPU-h):

| | CK | Key, second detector | LAION-CLAP | FAD, up to 40 s | FAD, first 20 s |
|---|---|---|---|---|---|
| Cloning | 24.4 ± 0.7 | 22.1 ± 2.1% | 0.310 ± 0.004 | 1.44 ± 0.06 | 1.04 ± 0.05 |
| DPO | 44.5 ± 3.5 | 37.5 ± 3.1% | 0.348 ± 0.003 | 1.36 ± 0.08 | 1.22 ± 0.07 |
| IPO | 44.3 ± 2.5 | 37.1 ± 4.4% | 0.350 ± 0.005 | 1.37 ± 0.07 | 1.24 ± 0.09 |
| R-DPO | 49.6 ± 1.5 | 43.8 ± 1.3% | 0.345 ± 0.004 | 1.41 ± 0.12 | 1.17 ± 0.10 |
| Dr. GRPO, matched KL | 61.8 ± 1.0 | 50.4 ± 1.3% | 0.345 ± 0.004 | 1.56 ± 0.18 | 1.23 ± 0.12 |
| GRPO | 63.7 ± 1.7 | 48.4 ± 0.8% | 0.345 ± 0.002 | 1.53 ± 0.14 | 1.22 ± 0.13 |

- **Online RL beats every offline method on the reward.** GRPO minus R-DPO, the best of them: reward +0.072 [+0.064, +0.081],
  exact key +13.3 points [+11.4, +15.1], +4.6 [+2.1, +7.1] with the second detector. Validity is 1.1 points lower. The reward
  lead is the same on the 351 untouched captions (+0.072 [+0.061, +0.082]) and on the 290 without near-copies (+0.068 [+0.057,
  +0.080]).
- **It also gets more out of the same distance from the base model.** Dr. GRPO with matched KL beats IPO by 0.083
  [+0.075, +0.092] reward and 17.8 points of key [+16.1, +19.5] although it stays closer to the base model (KL 38 against 51).
- **The cheap alternative is not enough:** cloning the best base samples closes a quarter of the gap between the base model and
  GRPO.
- **Sound does not separate these methods.** LAION-CLAP is 0.345 to 0.350 for all preference and RL methods. At equal length (first
  20 s) their FAD values lie within 0.07, less than the seeds of one method differ. The case for GRPO rests on key and instruments.
- DPO and IPO are level in reward (+0.005 [-0.001, +0.011]), but DPO moves twice as far from the base model.
- R-DPO beats DPO by 0.033 [+0.025, +0.041]. Do not sell this as a cure for long outputs: 98 to 100% of these pieces run into the
  384-step limit anyway, and the length term only changes how much each pair counts.

**Sampling more instead of training** (expected reward of the best of N samples, picked by the verifier):

| | 1 | 4 | 8 | 12 | 16 |
|---|---|---|---|---|---|
| Base model | 0.297 | 0.561 | 0.675 | 0.733 | 0.770 |
| R-DPO | 0.659 | 0.838 | 0.887 | 0.906 | 0.917 |
| GRPO | 0.731 | 0.875 | 0.908 | 0.923 | 0.931 |
| Text2midi | 0.502 | 0.739 | 0.815 | | |

One GRPO sample is worth the best of 12 from the base model.

**Limits of these results.**
- 97% of GRPO's pieces are cut off by the 384-step limit instead of ending by themselves (base model: 83%).
- LAION-CLAP and FAD depend on the checkpoint, the sound font and the length of the audio. Text2midi gets a CLAP score of 0.334 in
  our pipeline and 0.17 to 0.22 in the papers, so our values must only be compared with each other.
- CK is computed as in the papers. For Text2midi its own paper reports 33.6 and InferAlign measured 13.6; we get 39.0 with the
  blocks of training and 26.3 with the released code.
- Nobody has listened to the pieces yet in a controlled test. MIDI-LLM has not been run on our captions.

**Phase 1 is complete.** GPU-hours by purpose:

| Purpose | Jobs | GPU-h |
|---|---|---|
| Base model, speed work | 80682, 80683, 80710 | 0.57 |
| GRPO family, 6 settings x 3 seeds | 80743 to 80745, 80787 to 80789 | 4.58 |
| Offline methods, 36 tuning runs | 80742, 80786, 80800, 80810 | 1.80 |
| Offline methods, 4 settings x 3 seeds | 80811, 80817 to 80819 | 0.99 |
| Text2midi: settings, test, test as released | 80704, 80726, 80796 | 2.44 |
| Second key detector, our own CLAP | 80814, 80825 | 0.11 |
| Total | | 10.5 |

Jobs that did not go through, with no GPU time lost:
- 80791 and 80795 (CPU) ran out of memory: the audio scorer read the whole embedding file again for every piece. Fixed.
- 80746, 80790 and 80792 (CPU) were held by Slurm because they were submitted with `--export`. Cancelled and sent again.
- 80670 (CPU) failed at the start. 80671, 80705, 80731 and 80794 were stopped by us once they were no longer needed.
- The system moved 80711 (CPU) and 80810 (GPU) to other nodes, where they started over and finished.

**What this means for the next phases** (proposal; Tomer decides).
- Phase 2's targets (reward 0.85, exact key 80%) are above what real music of the same length reaches (0.678 and 65.7%). The run
  without KL penalty comes close (0.825 and 72.3%) and loses variety and sound. Pushing this model further would probably mostly
  teach it to please the reward.
- The two real weaknesses are sound and tempo/meter. Both sit in the tokenizer and the base model, not in the RL.
- Text2midi has both and lacks what GRPO adds. So try GRPO on Text2midi (the Phase 4 test, at most 5 GPU-hours) before Phase 2.

## 2026-12-16: Phase 4 test, GRPO on Text2midi

**Decision by Tomer:** do this test before Phase 2, at most 5 GPU-hours. The question: does our reward with GRPO also improve a
stronger public model, and what does it cost?

**Set-up (`rl_t2m.py`).** Only the model changes. Reward, group size (8), clipping and KL weight (0.02) are those of our own GRPO
runs, and the update rule is the same code (`clipped_update`; after splitting it out, old and new code give identical weights).
- Text2midi runs with the attention blocks it was trained with, at temperature 1. Its decoder is trained, its T5 caption encoder
  stays frozen, as in the authors' training. The KL penalty pulls towards the public checkpoint.
- An action is one token; a piece has up to 2,000. 9% of the pieces contain an end token, always followed by padding only, so a
  piece ends there.
- Checked: the log-probabilities recorded while sampling equal those of the trainer (mean difference 0.0002 per token in 32 bit,
  0.006 with the 16-bit trainer; clip range 0.2), and scoring from tokens reproduces the saved scores of 60 test pieces exactly.

**Cost of one iteration on an A100** (job 81313):

| Runs on the GPU | Pieces per run | Sampling | Scoring (waiting time) | Update | Memory per run |
|---|---|---|---|---|---|
| 1 | 128, 32-bit trainer | 34 s | 1.7 s | 7 s | 8.7 GB |
| 1 | 128, 16-bit trainer | 34 s | 0.8 s | 2.5 s | 10.3 GB |
| 1 | 256, 16-bit trainer | 34 s | 1.5 s | 5 s | 10.3 GB |
| 3 | 128 each, 16-bit trainer | 37 s | 1.4 s | 5 s | 6.5 GB |

- Feasible: it fits three times on a 40 GB card. Sampling takes 80 to 90% of the time, and its speed is limited by launching one
  token step after the other (17 ms), not by the GPU. A batch of 256 pieces costs as much time as one of 128, so we use 256.
- Sampling in 16 bit is not faster (15.9 against 16.6 ms per step) and moves the log-probabilities by up to 0.25, so we do not.

**Learning rate** (job 81337, 0.84 GPU-hours). 40 iterations of 32 captions x 8 pieces, seed 0, whole pieces of 2,000 tokens. The
three runs share one GPU (68 s per iteration) and see the same captions in the same order.

| Learning rate | Reward on training captions, it. 1-10 | 11-20 | 21-30 | 31-40 | Dev reward (64 captions x 4) at it. 0 / 20 / 40 | KL per piece, it. 31-40 |
|---|---|---|---|---|---|---|
| 1e-5 | 0.530 | 0.551 | 0.559 | 0.574 | 0.569 / 0.630 / 0.621 | 31 |
| 2e-5 | 0.521 | 0.550 | 0.570 | 0.596 | 0.569 / 0.632 / 0.632 | 73 |
| 4e-5 | 0.532 | 0.567 | 0.580 | 0.579 | 0.569 / 0.634 / 0.617 | 120 |

- All three learn. Validity goes from 97 to 99-100%, pitch-class entropy stays at 2.7 and the length at 1,900 to 2,000 tokens.
- The dev numbers do not separate the three (256 pieces, standard error about 0.02). The training captions do: in iterations 31-40,
  2e-5 is ahead of 1e-5 by 0.022 (standard error 0.005, paired by iteration) and of 4e-5 by 0.017 (0.006), with 40% less KL than
  4e-5. **Decision: 2e-5.** One seed only, so this picks a setting and is not a result.

**Shorter training pieces.** One score for 2,000 tokens is a weak signal, and sampling is most of the cost. On 96 dev captions x 4
pieces of the public model, the reward of the first 1,024 tokens agrees with that of the whole piece with r = 0.70 within a caption
(512 tokens: 0.40, and 17% of those pieces are shorter than the 8 seconds the verifier asks for). The final runs therefore train on
the first 1,024 tokens, at half the price. Every evaluation uses whole pieces. All three seeds start from the public model, so they
have the same history; the pilot's seed 0 is not continued.

**Final runs** (job 81577, started 22:15 UTC, limit 3 h 55 min so that the test stays below 5 GPU-hours): learning rate 2e-5,
300 iterations, seeds 0 to 2, then the test captions with 8 pieces each at temperature 1. The public model runs on the same
captions at temperature 1 as well; Phase 1 has it at 0.9, its best setting on dev.

**MIDI-LLM (looked up, not run).** Its weights are public (`slseanwu/MIDI-LLM_Llama-3.2-1B`, Llama 3.2 licence, 3.4 GB). A piece has
at most 2,046 tokens, three per note (onset, duration, instrument with pitch), so our key and instrument reward applies. It has no
tempo or meter tokens, so those two attributes cannot be steered, and at 1.47B parameters about one run fits on a GPU instead of
three. Text2midi is the better first choice; MIDI-LLM would be a second model for a paper.

## 2026-12-16: Preparing Phase 2 while the Text2midi runs train (CPU only)

**Where our model misses the key.** Detected key of 12 pieces per test caption (4 for each of 3 seeds):

| | Piece in the right key | Commonest key of a caption is right | Two pieces of a caption in the same key |
|---|---|---|---|
| Base model | 14.6% | 17% | 9% |
| GRPO | 63.7% | 76% | 62% |
| GRPO without KL penalty | 72.7% | 77% | 86% |

- Without the penalty the model becomes more consistent, not better at choosing the key. 59 of 467 captions are wrong in all
  three seeds; independent failures would give about 8.
- **The misses are in minor and rare keys.** GRPO without KL penalty, commonest key right: 88% of the major captions, 51% of the
  minor ones (22% have the right tonic in the wrong mode). C, G, F and D major 93 to 97%; F minor 22%, Eb minor 13%, Ab minor 0%.
- The same on dev, so it may guide Phase 2: DPO, IPO and R-DPO reach 59 to 63% on major and 31 to 34% on minor captions.
  Text2midi: 44 to 50% and 23 to 25%. Minor keys are 34% of the training captions.
- **The caption is not the problem** (`probe_key.py`, CPU job 81608). It names the key in 99.6% of the cases, and a small classifier
  can still read the exact key at every stage on the way into the model (5,000 other training captions):

| | Exact key | Major | Minor |
|---|---|---|---|
| Sentence embedding (384 numbers) | 99.5% | 99.4% | 99.6% |
| CLAP vector (256) | 98.5% | 98.7% | 98.2% |
| The 8 conditioning tokens | 97.3% | 97.5% | 97.0% |

- So the language model knows what is asked and has not learned to play it. Two likely reasons: groups of 8 rarely contain a
  correct piece for a rare key, and the reward gives half credit for the right tonic in the wrong mode, so a policy that always
  plays C major for C minor collects 0.5, its samples agree, and nothing is left to learn from. Both can be tested.

**A flaw in our sampler: notes without a pitch.** The model predicts the seven fields of a step side by side, and the sampler drew
them independently. The pitch head also covers steps that are not notes, so a step could come out as a note with the pitch "none".
The decoder turns that into MIDI note 109, a C sharp above the piano range.
- 7% of the notes in our samples are like this, and 98% of the pieces contain some. The original generator from April does the same.
  In 13.2 million steps of real music it never happens (2,000 pieces, job 81643).
- **Phase 1's reward comparisons stand.** Scoring saved samples again without these notes (December runs, 128 captions x 8) changes
  the reward by +0.003 (base), +0.007 (DPO), +0.006 (Dr. GRPO) and +0.001 (GRPO, standard error 0.004).
- **They do not explain our weaker sound** (CPU jobs 81633 to 81637, the same GRPO pieces without these notes, 3 seeds): FAD-VGGish
  1.53 to 1.68 (worse), FAD-CLAP 0.240 to 0.228 (better), LAION-CLAP 0.345 to 0.337 (slightly worse), CK -0.6 points [-1.5, +0.3],
  second key detector +0.2 [-0.5, +0.9]. So the fix makes the output correct, but it is no gain in these scores.
- Fixed in `rl_policy.py`: the step type is drawn first, the other fields only from values this type can have, and the trainer's
  log-probabilities use the same rule. `--free-fields` brings the old sampler back to repeat older runs. All later runs use the fix
  and need a new baseline.

**Transposed samples (`transpose.py`).** Shifting all pitched notes of a piece changes its key and nothing else. So every sample with
the right mode becomes a correct example for its caption, also in keys the model hardly plays. On the 80,000 base samples used for
DPO, 53% can be moved this way and 97% of the captions get at least one such piece. The share in the right key after moving was 76%
instead of 100%, which is how the notes without a pitch were found. The file has to be made again from new samples.

## 2026-12-18: Phase 4 test, results

Job 81577 ran 3 h 32 min and ended by itself on 17 Dec, 01:46 UTC. The scoring jobs 81604 to 81607 (CPU) followed. The results were
read a day later because the portal sign-in had expired; nothing was lost.

**Test captions** (467 captions x 8 pieces, temperature 1, whole pieces of 2,000 tokens; 3 seeds, ± is the standard deviation over
seeds; differences are paired by caption with 95% bootstrap intervals; the audio and key checks use 4 pieces per caption).

| | Public Text2midi | Text2midi + GRPO | Difference | Our model + GRPO (Phase 1) |
|---|---|---|---|---|
| Reward | 0.506 | **0.666 ± 0.007** | +0.160 [+0.147, +0.173] | 0.731 ± 0.019 |
| Exact key | 37.0% | 57.8 ± 0.8% | +20.8 [+18.5, +23.0] | 62.6 ± 2.4% |
| Instruments (F1) | 0.627 | 0.702 ± 0.004 | +0.074 [+0.066, +0.082] | 0.763 ± 0.020 |
| Valid | 95.3% | 99.7 ± 0.1% | +4.4 [+3.3, +5.6] | 98.9 ± 0.4% |
| Pitch-class entropy (bits) | 2.70 | 2.68 ± 0.01 | -0.02 [-0.04, +0.00] | 2.88 ± 0.05 |
| Key, music21 (CK) | 37.4% | 58.1 ± 1.4% | +20.7 [+18.0, +23.4] | 63.7 ± 1.7% |
| Key, second detector | 35.9% | 53.6 ± 1.3% | +17.7 [+15.0, +20.3] | 48.4 ± 0.8% |
| Text to audio (LAION-CLAP) | 0.353 | 0.395 ± 0.009 | +0.042 [+0.037, +0.046] | 0.345 ± 0.002 |
| FAD-VGGish, whole piece / first 20 s | 0.448 / 0.278 | 0.593 ± 0.083 / 0.505 ± 0.043 | +0.145 / +0.227 (worse) | 1.531 / 1.222 |
| FAD-CLAP | 0.051 | 0.059 ± 0.008 | +0.009 (worse) | 0.240 |
| Tempo in the right bin (TB) | 62.1% | 50.1 ± 1.7% | **-12.0 [-14.0, -10.1]** | 39.9% |
| Tempo within tolerance (TBT) | 88.1% | 81.5 ± 0.2% | -6.6 [-8.3, -4.9] | 66.8% |
| Meter right | 94.1% | 89.4 ± 1.2% | -4.7 [-6.3, -3.1] | 81.6% |
| KL to the public model, per piece | 0 | 199 ± 10 | | 59 |
| Length | 40 s | 44 s | +3.6 [+2.6, +4.7] | 25 s |

- **It works.** Our reward and the same GRPO code raise the reward of a public model nobody here trained by 0.16, with a spread of
  0.007 over three seeds. Both key detectors that the reward never saw confirm the gain in the key, and the text-to-audio score
  rises too. Against the public model at temperature 0.9 the gain is +0.164 on all captions, +0.160 [+0.145, +0.176] on the 351
  untouched captions and +0.169 [+0.150, +0.188] on the 290 without near-copies.
- **It is not free.** The reward does not look at tempo or meter, and both get worse: 12 points fewer pieces in the right tempo
  bin, 5 points fewer in the right meter. FAD rises as well, most in the first 20 seconds. By our own rule (the independent
  checks must not get worse) this run does not count as plainly better than the public model. The public model at temperature
  0.9 (Phase 1's setting) is no better than at 1.0 on reward and key, so the choice of temperature does not change this.
- **Against sampling more.** The expected reward of the best of n pieces of the public model is 0.632 (n = 2), 0.696 (3), 0.735 (4)
  and 0.809 (8). One piece of the trained model (0.666) is worth between two and three of the public one, without the verifier at
  generation time. The best of 8 of the trained model is 0.852.
- **Minor keys are the weak spot here too.** Exact key on major captions 45 to 66%, on minor captions 23 to 43%. Our own model:
  75% and 42%.
- **Against our own model after GRPO.** Ours has the higher reward (0.731) and CK (63.7). Text2midi + GRPO is ahead on everything
  that listens: second key detector 53.6 against 48.4, CLAP 0.395 against 0.345, FAD 0.59 against 1.53, tempo and meter. It plays
  44 seconds with tempo and meter changes; ours plays 25 seconds in 4/4 at 120.

**During training** (mean of 3 seeds). Dev: 64 captions x 4 whole pieces. Training: the first 1,024 tokens of 256 pieces per iteration.

| Iteration | 0 | 50 | 100 | 150 | 200 | 250 | 300 |
|---|---|---|---|---|---|---|---|
| Dev reward | 0.550 | 0.655 | 0.689 | 0.693 | 0.696 | 0.715 | 0.708 |
| Dev exact key | 41.7% | 57.0% | 62.5% | 61.6% | 62.2% | 65.8% | 64.5% |
| Training reward, mean of the 50 iterations before | | 0.567 | 0.621 | 0.636 | 0.646 | 0.655 | 0.653 |
| KL per piece (1,024 tokens) | | 40 | 71 | 84 | 93 | 102 | 107 |

- Most of the gain comes in the first 100 iterations (0.4 GPU-hours per seed). After that the reward creeps up while the KL keeps
  growing, so more iterations of the same kind are a poor use of time. Dev starts higher than test (0.550 against 0.506), probably because Text2midi was
  trained on the dev captions.
- The KL on whole pieces (199) is twice that of the 1,024 tokens it was trained on (107): the second half of a piece is never
  scored during training and still moves.

**Answers to the plan's three questions.** Weights public: yes. Rollout speed: 35 s for 256 pieces of 1,024 tokens with three runs
on one GPU, so 300 iterations cost 1.2 GPU-hours per seed. Memory: 10 GB per run with 16-bit updates in portions of 8 pieces; three
runs peak at 39.5 GB on the 40 GB card.

**What a full Phase 4 would need** (about 60 GPU-hours in the plan, above the 40 that need Tomer's OK; not started):
- tempo and meter in the reward, since Text2midi's captions name both and the verifier can read both from the MIDI;
- a comparison with inference-time alignment at equal cost, not only with best-of-n;
- the Phase 2 ideas that also apply here: transposed pieces as free correct examples, more weight on minor keys, a decaying
  learning rate, scoring more than the first half of a piece.

**GPU-hours of the test:** benchmark 0.16 (81313), learning rate 0.84 (81337), final runs 3.53 (81577): **4.53 of the 5 allowed**.
Total since the start: 21.4 of 300.

## 2026-12-18: Phase 2, first steps

**Decision by Tomer:** start Phase 2. Everything from here on uses the corrected sampler. Numbers are on **dev**: the first 256 dev
captions x 16 pieces, temperature 1. The test captions stay closed until the final runs.

**New reference points and the two changes for the weak keys** (jobs 83538 and 83539, 2.68 GPU-h; GRPO as in Phase 1: lr 1e-5,
16 captions x 8 pieces, 500 iterations; ± is the standard deviation over seeds).

| Run | Seeds | Reward | Exact key | Major captions | Minor captions | Instruments | Valid | Entropy | KL per piece |
|---|---|---|---|---|---|---|---|---|---|
| Base model | 1 | 0.325 | 16.7% | 18.1% | 13.8% | 0.560 | 79.0% | 2.98 | 0 |
| Phase 1's GRPO policies, sampled with the fix | 3 | 0.746 ± 0.019 | 65.6 ± 3.3% | 74.3% | 46.0% | 0.767 | 99.2% | 2.79 | 53 |
| GRPO trained with the fix (`p2_grpo`) | 3 | **0.756 ± 0.006** | 67.8 ± 0.9% | 76.0 ± 1.0% | 49.6 ± 2.6% | 0.772 | 99.5% | 2.88 | 52 |
| + captions in missed keys more often (`--hard 1`) | 2 | 0.758 ± 0.004 | 69.3 ± 0.4% | 76.6% | 52.8% | 0.758 | 99.5% | 2.86 | 55 |
| + no half credit for the wrong mode (`exact_key`) | 2 | 0.747 ± 0.016 | 67.5 ± 2.7% | 76.4% | 47.5% | 0.769 | 98.9% | 2.88 | 49 |
| + both | 2 | 0.741 ± 0.004 | 67.0 ± 0.3% | 73.2% | 52.9% | 0.763 | 98.9% | 2.85 | 51 |

- **The sampler fix costs nothing and gains nothing in reward.** Policies trained with the old sampler work with the new one, and
  training with it gives the same level. `p2_grpo` is the reference for the rest of the phase.
- **Neither change helps (negative result).** With `--hard 1` half of the training captions are minor instead of a third, and minor
  captions gain 3 points, about one standard deviation of the reference seeds, while the instruments lose 0.014. Removing the half
  credit changes nothing. So the two explanations from 16 Dec are wrong: the minor keys are not held back by too few captions or
  by the half credit.

**Where the trained policy loses reward** (`p2_grpo` seed 0, 4,096 dev pieces, CPU job 83652). Of the 0.24 missing to a reward of 1,
0.120 is lost on the key, 0.119 on the instruments and 0.002 on invalid pieces.

| Detected key | Right | Same tonic, other mode | Relative key | A fifth away | Other |
|---|---|---|---|---|---|
| Major captions | 75.9% | 5.5% | 2.3% | 12.6% | 3.7% |
| Minor captions | 52.5% | **26.5%** | 3.6% | 6.6% | 10.9% |

- For a minor caption the policy finds the tonic in 79% of the pieces and then plays major on it in a third of those.
- Instruments: precision 0.75, recall 0.84; 3.2 families asked for, 3.8 played. One family asked for: F1 0.93. Two or more: 0.68 to
  0.76. Extra families are mostly drums (0.23 per piece), bass (0.19) and guitar (0.16). Rare families are missing when asked for:
  synth effects in 96% of the pieces, synth lead 71%, ethnic 60%, pipe 47%; drums in 26%.
- **How much of the instruments is in the caption at all** (`probe_key.py`, CPU job 83655): a small classifier that reads the
  instrument families from the 8 conditioning tokens reaches F1 0.92 (precision 0.92, recall 0.95) on 5,000 other training
  captions, scored as the reward scores a piece. From the sentence embedding it is 0.93. So the instrument half of the reward has a
  ceiling near 0.92, the policy is at 0.77, and the reward as a whole cannot go much above 0.95.

**Cloning on transposed pieces (negative result).** New base samples, 10,000 training captions x 8 (`p2_data`, part of job 83538):
reward 0.330, valid 80.8%. `transpose.py` (CPU job 83540): 53.9% of the pieces have the right mode and are moved into the caption's
key; after moving, the exact key is 100%, which confirms the sampler fix. 98% of the captions get at least one such piece. The best of
8 goes from 0.725 to 0.862 for major and from 0.670 to 0.816 for minor captions. Cloning (job 83541, 0.34 GPU-h, 3 epochs, pieces
with reward of at least 0.75):

| Training pieces | lr | Reward | Exact key | Instruments | Valid |
|---|---|---|---|---|---|
| as sampled, best per caption | 3e-5 | 0.418 | 24.2% | 0.610 | 88.8% |
| transposed, best per caption (8,974 pieces, mean reward 0.881) | 3e-5 | 0.412 | 21.3% | 0.637 | 87.5% |
| transposed, best per caption | 1e-4 | 0.455 | 23.9% | 0.644 | 93.5% |
| transposed, best 4 per caption (22,273 pieces) | 3e-5 | 0.419 | 23.0% | 0.599 | 91.7% |
| transposed, best 4 per caption | 1e-4 | 0.428 | 23.9% | 0.593 | 92.8% |

- Every training piece is in its caption's key, and the cloned policy still plays the right key in only 21 to 24%, no more than
  after cloning pieces as sampled. A likelihood loss spreads over 360 steps x 7 fields, and the key is a small part of it; 9,000
  to 22,000 pieces do not teach it. GRPO reaches 68% from 64,000 pieces that it only scores.
- Transposition stays useful as a cheap way to make correct examples; cloning is not the way to use them.


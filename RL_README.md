# RL with verifiable rewards for text-to-MIDI

RL class project (Sherry Yang, Fall 2026). Fine-tunes the text-conditioned
CompoundGPT with GRPO, DPO, IPO and R-DPO against a verifier that checks the
caption's key and instruments, and compares against best-of-N.

## What's here

| File | What it does |
|---|---|
| `src/rewards.py` | Verifier: key (Aarden-Essen, = music21 default, 98% agreement on Bach chorales), instrument-family F1, validity gate |
| `src/rl_policy.py` | KV-cached batched sampler, exact per-step log-probs, loading (policy is a deep copy; CLAP keeps the original weights) |
| `src/rl_common.py` | MidiCaps prompts + targets, parallel reward pool, best-of-N estimator, reward modes |
| `src/rl_generate.py` | Sample N per prompt, score, save; = evaluation, best-of-N baseline, DPO data |
| `src/rl_dpo.py` | DPO / IPO / R-DPO on verifier-ranked pairs |
| `src/transpose.py` | Moves saved samples into the key of their caption and scores them again: correct examples in every key, for cloning and DPO |
| `src/rl_bc.py` | Filtered behaviour cloning: supervised training on the best base sample per caption, from the same data as DPO |
| `src/rl_grpo.py` | GRPO (+ Dr. GRPO / DAPO variants, KL, reward-hacking ablation) |
| `src/rl_report.py` | One results table (mean ± sd over seeds) + training curves |
| `src/rl_independent_eval.py` | Re-scores saved samples with checks the reward never saw: CLAP caption retrieval and a second key detector |
| `src/text2midi.py`, `src/check_text2midi.py` | Runs the public Text2midi model on our captions; the check compares it with the authors' code |
| `src/rl_t2m.py` | GRPO on Text2midi: same reward and update rule as `rl_grpo.py`; can be paused and continued |
| `src/export_midi.py` | MIDI files of any run (or of the real MidiCaps pieces) as one zip, so all systems are scored from files |
| `src/protocol_eval.py` | The papers' scores (CK, CKD, TB, TBT, meter) with music21 9.1.0, plus our verifier, from the MIDI files |
| `src/audio_eval.py` | Renders the files and computes LAION-CLAP similarity and Frechet audio distance |
| `src/compare.py` | Results table: mean ± sd over seeds, 95% intervals over captions, paired differences |
| `src/make_splits.py` | Builds the frozen dev/test splits and reports base-model leakage |
| `src/rebuild_base_list.py` | Repeats the draw of the base model's 10,000 training files and checks it against the validation loss in the checkpoint |
| `src/find_base_files.py` | Independent check of that list: which files the base model has seen, read from the model itself |
| `src/probe_key.py` | Where on its way into our model a caption loses its key: small classifiers at each stage, CPU only |
| `src/near_copies.py` | Near-copies of the same song in MidiCaps, so that versions of training songs do not stay in the test set |
| `src/bench_rl.py` | Seconds per part of a GRPO iteration, and sampler/trainer agreement on the GPU |
| `slurm/rl/` | Setup, one job per stage, `pack.slurm`, which runs a list of commands side by side on one GPU, and `cpu.slurm` for one command on a CPU node |
| `tests/` | 114 tests: verifier, log-prob exactness, GRPO raises a toy reward, scoring code, end-to-end script runs |

## Design decisions worth knowing

- **Tempo and time signature are not rewarded.** The compound tokenizer drops those tokens and
  `decode_compound` renders everything at 4/4, 120 BPM, so the policy cannot control them.
  Say so in the write-up.
- **Action = one step whose fields fit together.** The step type is drawn first, then the other fields from the values this
  type can have; `log pi(step)` uses the same restriction, so it is exact. Runs up to Phase 1 drew the fields independently, and
  7% of their notes had no pitch (decoded as a very high C sharp). `--free-fields` brings that sampler back to repeat them.
  `test_sampler_logp_equals_teacher_forced_logp` checks the sampler and training log-probs agree to 1e-4.
- **Post-processing is part of the reward**, not the policy (truncate to last bar, drop pitch bends),
  so no steps are masked out of the gradient.
- **RL needs no MIDI files**, only MidiCaps captions + attributes (`train.json`, 428 MB).
- **Frozen splits** (`splits/*.txt`, built once by `src/make_splits.py`): `dev` = 256 captions for every tuning
  decision and the in-training evaluation; `test` = 467 captions, the 512 held-out ones that earlier runs used minus 45
  whose piece is a near-copy of a song the base model was trained on (`test_leaked.txt`); `train` = the rest, minus
  MidiCaps' official test rows and minus any caption whose text also appears in dev or test. `test_no_copies.txt` is the
  strictest subset: 290 test captions whose piece has no near-copy anywhere in MidiCaps. `rl_generate.py` defaults to
  `--split dev`; use `--split test` for final numbers only.
- **What the base model saw:** 10,000 files (`splits/base_files_10k.txt`), drawn from the first 50,000 rows of
  `train.json` that are not official test rows. The CLAP model and the prefix projector used the same files
  (`data/midicaps_10k.jsonl` in their stored args).

## Phase 1 runs (from the repo root on the cluster)

```bash
A=<ACCOUNT>
sbatch --account=$A slurm/rl/12_eval_env.slurm                        # once: music21 9.1.0, FluidSynth, caption file
# the splits are frozen in the repo; 09_base_list.slurm, 17_near_copies.slurm and make_splits.py show how they were made
bash slurm/rl/lists/make_phase1.sh                                    # writes the run lists (kept in the repo)

pack() { sbatch --account=$A --job-name=$1 slurm/rl/pack.slurm slurm/rl/lists/$1.txt 3; }       # 3 runs share one A100
for l in tune_offline tune_offline2 tune_offline3 tune_offline4; do pack $l; done               # settings, on dev
for l in p1_grpo p1_drgrpo p1_drgrpo_kl006 p1_grpo_nogate p1_grpo_kl0 p1_grpo_kl01 p1_bc p1_dpo p1_ipo p1_rdpo; do pack $l; done
pack t2m_test_trained; pack t2m_test_released                         # Text2midi

# scores from the MIDI files, on a CPU node. Pass settings like this, not with --export: that gets jobs held
# (INDEP=1 adds the second key detector and our own CLAP, so the two GPU jobs below are not needed for new runs)
AUDIO=1 REAL=1 sbatch --account=$A slurm/rl/13_score.slurm runs/base_eval_t1                     # REAL=1 once: real pieces
AUDIO=1 sbatch --account=$A slurm/rl/13_score.slurm runs/eval_p1_grpo_s0 runs/eval_p1_grpo_s1 runs/eval_p1_grpo_s2
pack indep1; pack indep2                                              # second key detector, our own CLAP (2 GPU minutes)

python src/compare.py --drop splits/test_leaked.txt --baseline base base=runs/base_eval_t1 \
  grpo=runs/eval_p1_grpo_s0,runs/eval_p1_grpo_s1,runs/eval_p1_grpo_s2
```

One GRPO run costs 0.25 GPU-hours this way, test evaluation included. A finished run leaves `runs/.done/<name>`, so a job that
was cut short can be submitted again. Text2midi's weights (`amaai-lab/text2midi`) go to `ext/text2midi`, the extracted MidiCaps
files to `data/midicaps`. Results and what they mean: `RL_LOG.md`.

## GRPO on Text2midi (Phase 4 test)

```bash
bash slurm/rl/lists/make_t2m.sh                                       # writes t2m_pilot.txt and t2m_final.txt
pack t2m_pilot                                                        # three learning rates, 40 iterations each, then pause
pack t2m_final                                                        # three seeds, 300 iterations, then the test captions
```

Three runs fit on one A100 (10 GB each). One iteration is 32 captions x 8 pieces of 1,024 tokens and takes 36 s for all three
runs together. A policy is evaluated with `src/text2midi.py --policy-ckpt runs/<run>/policy_final.pt`.

## First runs, December 2 and 3 (one job per stage)

```bash
ROOT=/scratch/$USER/bach-gpt bash slurm/rl/00_setup_login.sh          # login node, once
sbatch --account=<ACCOUNT> slurm/rl/01_baseline.slurm                 # base model numbers
sbatch --account=<ACCOUNT> slurm/rl/02_dpo_data.slurm                 # base samples for DPO pairs
sbatch --account=<ACCOUNT> --array=0 slurm/rl/04_grpo.slurm           # ONE GRPO run first: check curves
# once 02 is done and grpo_s0 looks healthy:
sbatch --account=<ACCOUNT> slurm/rl/03_dpo.slurm                      # 4 configs x 3 seeds
sbatch --account=<ACCOUNT> --array=1-17 slurm/rl/04_grpo.slurm        # remaining GRPO grid
sbatch --account=<ACCOUNT> slurm/rl/05_eval.slurm                     # eval everything + report
```

Submit from the repo root (log paths are relative). Partition is `c12m85-a100-1` as in the existing
scripts; change it if your allocation uses another.

## Experiments

| Config | What it tests |
|---|---|
| `base_eval_t1`, `base_eval_t09` | Base model at RL sampler settings and at the original decoding settings; best-of-1..16 curve |
| `dpo`, `dpo_b05` | Offline DPO on verifier-ranked pairs; beta 0.1 vs 0.5 |
| `ipo` | IPO: does the bounded loss avoid DPO's overconfidence / likelihood displacement? |
| `rdpo` | R-DPO length penalty: does length drift appear, and does it fix it? |
| `grpo` | GRPO, std-normalised advantages, KL 0.02 (main method) |
| `drgrpo` | Dr. GRPO: mean-only advantages |
| `dapo` | DAPO-style: clip-higher, drop flat groups, token-level loss, no KL |
| `grpo_kl0`, `grpo_kl01` | KL leash off / strong: reward vs. drift trade-off |
| `grpo_nogate` | Validity gate removed: the reward-hacking demonstration |
| `grpo_main_s1`, `_s2` (`06_seeds`) | Extra seeds of the main config (lr 1e-5, 16 captions x 8, 500 iters) |
| `grpo_prefix_plr*_s*` (`07_prefix`) | Same config with the prefix projector trained too (`--train-prefix`), paired by seed with `06_seeds`: is the frozen conditioning layer the ceiling? |

What to watch in the logs: `eval_reward`, `eval_valid` (falling = hacking), `kl`,
`eval_length` (R-DPO story), `chosen_logratio` and `rejected_logratio` both falling (likelihood displacement),
`frac_flat_groups` (high = no learning signal).

Measured GPU-hours per run are in `RL_LOG.md`.

## Local tests

```bash
python -m pytest tests -q        # CPU, ~10 s, no checkpoints needed
```

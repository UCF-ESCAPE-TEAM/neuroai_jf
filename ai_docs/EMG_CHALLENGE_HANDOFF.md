# EMG challenge handoff: project memory and NeuralBench setup

*Written 2026-12-07 from the claude.ai project "EMG_Challenge" (saved memory plus the project's handoff docs). Put this file at the root of the `neuroai_jf` clone, or paste it into the first message of a Claude Code or Orca session. It has three parts: what is remembered about the challenge work, how to set up NeuralBench on a new machine, and where the detailed docs live.*

*The challenge's sealed phase ended 2026-11-21. Everything below is the state at the last recorded update (2026-11-23); check the repos for anything newer.*

---

## Part 1. What is remembered about the challenge

### 1.1 Task and contract

- NeurIPS 2026 EEG/EMG Foundation Challenge, Track 4 EMG-to-Pose (emg2pose), trained with NeuralBench.
- Input `(B, 16, 10000)` float32 EMG at 2 kHz (5 s windows); output `(B, 20, 10000)` joint angles in radians. Scored as MAE in degrees on the `user_stage` partition (unseen users doing unseen stages).
- Budget: 60 min on one A100 for the whole test set. Bidirectional processing inside a window is allowed. Modifying the scoring harness disqualifies.
- NeuralBench models return time-major `(B, T, n_outputs)`; the submission wrapper transposes.
- Inference uses fixed 5 s windows.
- Phases: warm-up ended Oct 25; sealed phase Oct 28 to Nov 21 2026, one submission per day; top three get a reproducibility audit.

### 1.2 Repositories

| Repo | Role |
|---|---|
| `github.com/UCF-ESCAPE-TEAM/neuroai_jf`, branch `emg-pose-cnn` (SSH remote; originally `jiruifu/neuroai_jf`; upstream `facebookresearch/neuroai`) | Fork holding NeuralTrain models and NeuralBench configs. Installed editable so models can be pushed and trained on other machines. |
| `github.com/UCF-ESCAPE-TEAM/NIPS_CHALLENGE_2026` (`main`) | Team scripts: `prepare_submission/extract_weights_rev1.py`, `shell/run_submissions.sh`, `submission/<model>/submission.py` (one folder per model, `weights.pt` git-ignored). |
| `github.com/UCF-ESCAPE-TEAM/2026-competition` (fork of `neural-interfaces26/2026-competition`) | Official benchopt harness for local testing. |
| `github.com/UCF-ESCAPE-TEAM/IROS_2027` | Follow-up paper repo (standalone CaEmgMamba, OHEM and GHM losses). |

Claude had push access to `neuroai_jf` and `NIPS_CHALLENGE_2026` from the claude.ai project. A new session needs its own credentials.

### 1.3 Machines and paths

- **Lab workstation** (`wenlab-workstation`): results under `/home/jerry/Challenge_2026/result`.
- **UCF Newton SLURM cluster**: dirs `/lustre/fs1/home/ji045311/challenge_2026/{Data,Cache,Result,neuroai_jf}`; 2 GPUs per node; password login only, no SSH keys.
  - Login node `evuser2` has a 100-process limit and an address-space cap. Importing torch there fails with `MemoryError`. Launch NeuralBench from an interactive compute node (for example `evc29`) or inside an sbatch job with `CLUSTER: null`. Never from the login node.
  - Default partition `normal`, GPU nodes `evc22-50`. Also `preemptable`, `short`, `highgpu` (`evc101-104`).
  - Modules `anaconda/anaconda-2024.10` and `cuda/cuda-12.6.0`, conda env `challenge_2026`.
  - Run `module purge` before `sbatch`, or the job's `.err` loops on "conda init".
- **DGX Spark** (aarch64, CUDA 13) and a Mac (code and `--debug` only; training has no CPU fallback).

### 1.4 Team

- Jirui: models, training, submissions.
- Haonan: dataset analysis. On Nov 1 2026 he added the `heldout_user` and `heldout_stage` test-set variants (`tasks/emg/pose/datasets/`, selected with `--dataset`) and measured the IK-failure losses below. He uses his own Claude on the same repos.

### 1.5 Models built, with scores

Codabench MAE in degrees. Baseline VEMG2Pose is 16.78.

| Model / run | What it is | Score |
|---|---|---|
| StTcnPose raw | EEGNet-style spatial block + TCN, first version | 16.96 / 16.98 |
| StTcnPose R0 | front-end filters and normalisation off | 19.41 |
| **StTcnPose R1** | front end on (`zscore`), `f1 32, f2 128, tcn_filters 128` | **16.60, best overall** |
| StTcnPose, plain L1, original widths | control | 17.23 |
| StTcnPose + GHM-R run 1 (mu 0.1) | hard-example loss | 17.53, worse than its L1 control |
| StLstmPose v1 | R1 trunk + VEMG2Pose-style LSTM decoder | 17.06 |
| ca_emgmamba, first submission | vel head, OHEM, 75 epochs | 19.01 (warm-up) |
| CaEmgMamba R0 | baseline vel-head run | 17.41 |
| CaEmgMamba R2a | 2 Mamba layers | 17.40 |
| CaEmgMamba R2b | unidirectional | 17.69 |
| **CaEmgMamba R5** | C-Mixup (`CaEmgMambaCMixup`) | **17.32, best Mamba**; local heldout_user 12.14, heldout_stage 16.04 |
| CaEmgMamba R4 | time-stretch; killed by the job time limit at epoch 40 of 100 | comparable to R5 |
| CaEmgMamba R1 | `min_finite_target_fraction 0.5` | failed, out of memory |
| CaEmgMamba R3 | | was running on Newton at last update |

CaEmgMamba numbers are from the sealed final phase (Nov 12 2026) and are tracked in the "EMG Mamba Tune" Google Sheet. The tuning plan (runs R0 to R11 plus an ensemble S1) is the Google Doc "CaEmgMamba tuning plan (NeurIPS 2026 Track 4)".

Other models in the fork:

- `ulhm_pose` (Universal Latent Homeomorphic Manifolds), `neuraldrive_pose` (decomposition-inspired CNN), `cnn1d_pose` (smoke-test template).
- `st_tcn_pose_ghm`, `st_tcn_pose_ohem` (`StTcnPoseOhem`), `st_tcn_pose_cmixup` (`StTcnPoseCMixup`).
- `st_pose_transformer` and `st_vel_transformer`, each with `_ghm` and `_l1` variants (a 2 models x 3 losses grid) and `_newton` YAMLs. Not trained at last update.
- `emg_vel_transformer`: StVelTransformer with the channel gate reading the raw 5 s window (`gate_excite: mlp|eca`). Not trained at last update.
- `ca_emgmamba` (`head: pose | vel`), in the fork since commit `5593655` with `_newton` YAMLs; submissions `CaEmgMambaPose`, `CaEmgMambaVel`, plus `submission/ca_emgmamba_vel_{R2a,R4,R5}/`.
- `emgformer_{s,m,l}`: EMGFormer S/M/L from the EgoEMG paper (Xi et al. 2026), with the paper's filter as a switchable part. Pushed Nov 23 2026.

### 1.6 CaEmgMamba design

```
EMG (B, 16, 10000) @ 2 kHz
 -> WindowNorm     z-score per electrode over the window, no parameters
 -> ConvStem       3 x [Conv1d(stride) -> GroupNorm(8) -> GELU -> Dropout -> channel attention]
                   k 31/9/5, stride 5/4/2, channels 64/128/192 : 2000 -> 400 -> 100 -> 50 Hz
 -> MambaEncoder   4 bidirectional Mamba layers, d_model 192, d_state 16, expand 2, d_conv 4
 -> head           pose: 20 absolute angles per frame
                   vel : position + velocity readouts, complementary fusion
 -> x40 linear upsample -> (B, 10000, 20)
```

- Channel attention is SE by default, ECA optional; gain `2 * sigmoid(.)`, zero-initialised so every gate starts as the identity.
- `scan_impl: auto` uses the `mamba_ssm` CUDA kernel when available, otherwise a pure-PyTorch loop with the same weights. Submissions force the pure-PyTorch scan.
- Loss and optimiser: OHEM (keep 30 %, easy weight 0.1), AdamW 3e-4, OneCycleLR, weight decay 0.05, clip 1.0.
- Design choices made on purpose: no `EmgPreproc` front end, no spatial block and nothing from EEGNet (the armband is a ring of interference-EMG electrodes, so a depthwise spatial convolution is not justified), original Mamba rather than Mamba-2 or Mamba-3.

### 1.7 Lessons learned

1. **Per-window normalisation inside the model is mandatory.** The server delivers EMG at std about 1e2 while NeuralBench batches were 1e5 to 1e6. Without it R0 scored 19.41 on Codabench against 16.66 locally.
2. **Checkpoints carry no hyper-parameters**, and `best.ckpt` is deleted at exit unless the YAML sets `delete_checkpoints_on_exit: false`.
3. **Ctrl+C is graceful** (runs the test stage, then may delete the checkpoint). `kill -TERM` or `scancel` keeps `best.ckpt`.
4. **Width before depth.** Doubling the three StTcnPose widths gave -0.36 degrees.
5. **Architecture alone has plateaued.** R1, StLstmPose and VEMG2Pose all land within half a degree; the gap is train users/stages against test users/stages. Training procedure and data are the levers.
6. **OHEM was the best loss** in the ablation. GHM-R (mu 0.1) down-weighted the hard tail and was worse than L1.
7. **C-Mixup improved inter-stage generalisation** on CaEmgMamba (R5).
8. **CaEmgMamba generalises to new users better than to new stages**: heldout_user about 12.1 to 12.6 degrees against heldout_stage about 16.0 to 16.9.
9. **`min_finite_target_fraction: 1.0` drops 44 % of labelled training frames** (windows 96k to 180k at 0.5). Throwing loses about 95 % of windows and Punch about 77 %. Setting 0.5 changes the config hash and makes local val/test not comparable with 1.0 runs.
10. **Seed grid is trimmed to seed 33 only.**

### 1.8 Follow-up direction

- IROS 2027 paper (deadline 1 Mar 2027) built on CaEmgMamba. As of 2026-12-07 the leaning is toward emg2pose-style continuous pose regression over pure gesture recognition.
- For that paper: a decoder robust to different window lengths is of interest (Mamba Modulation, Lu et al., NeurIPS 2025).

---

## Part 2. NeuralBench setup on a new machine

Two conda environments. Keep them separate: the competition repo pins the released `neuralbench==0.4.0`, which would replace the editable fork install.

| Environment | Purpose | Source |
|---|---|---|
| `neuroai` (called `challenge_2026` on Newton) | Train with NeuralBench using the fork's model code | `neuroai_jf`, branch `emg-pose-cnn`, editable |
| `compet` | Test and zip Codabench submissions with benchopt | `2026-competition` clone + `benchopt` from PyPI |

Suggested layout:

```
~/Challenge_2026/
├── neuroai_jf/          # env "neuroai"
├── 2026-competition/    # env "compet"
├── NIPS_CHALLENGE_2026/ # team scripts and submission.py files
└── submission/          # one folder per model: submission.py + weights.pt
```

### 2.1 Training environment

```bash
conda create -n neuroai python=3.12 pip -y      # Python >= 3.12 is required
conda activate neuroai
python -m pip install -U pip

# Install torch FIRST, matching the machine:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126   # x86-64 NVIDIA
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 # DGX Spark
# pip install torch torchvision torchaudio                                                    # Mac, code only
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"   # must be True to train

cd ~/Challenge_2026
git clone git@github.com:UCF-ESCAPE-TEAM/neuroai_jf.git
cd neuroai_jf
git checkout emg-pose-cnn
git remote add upstream https://github.com/facebookresearch/neuroai.git

# One -e per path, in this order:
pip install -e neuralset-repo
pip install -e 'neuralfetch-repo/.[quickstart]'
pip install -e neuraltrain-repo
pip install -e 'neuralbench-repo/.[dev]'
pip install 'eegdash>=0.8.2'          # emg2pose downloader
pip install mamba-ssm                 # optional fast scan for ca_emgmamba; compiles CUDA code
```

Verify that both paths are inside the clone, not `site-packages`:

```bash
python -c "import neuraltrain, neuralbench; print(neuraltrain.__file__); print(neuralbench.__file__)"
neuralbench --help
```

If one is in `site-packages`: `pip uninstall -y <pkg>` and repeat its `-e` install.

### 2.2 Per-machine config

Write `~/.neuralbench/config.json` before the first run. Without it a run falls back to `/tmp/neuralbench`, which is wiped.

```json
{
  "USER": "jerry",
  "ENTITY_NAME": "jerry",
  "PROJECT_NAME": "neuralbench",
  "DATA_DIR": "/data/neuralbench/data",
  "CACHE_DIR": "/data/neuralbench/cache",
  "SAVE_DIR": "/data/neuralbench/results",
  "CLUSTER": null,
  "N_CPUS": 16
}
```

- The first six keys are required; a missing one fails with a bare `KeyError`.
- `"CLUSTER": null` runs locally. On SLURM use `"auto"` and add `"SLURM_PARTITION": "normal"`.
- `N_CPUS` sets dataloader workers.
- Disk for Track 4: about 330 GB in `DATA_DIR` and 440 GB in `CACHE_DIR`.
- `NEURALBENCH_CONFIG=/path/other.json` selects a different config.

### 2.3 Data and first run

```bash
neuralbench emg pose -m cnn1d_pose --download
bash scripts/fix_emg2pose_sidecars.sh
neuralbench emg pose -m cnn1d_pose --prepare
neuralbench emg pose -m cnn1d_pose --debug        # 2 epochs x 5 batches
```

### 2.4 Training commands

```bash
neuralbench emg pose -m <model> --debug                    # smoke test
neuralbench emg pose -m <model>                            # full run; -f forces a rerun, -r retries a failed job
neuralbench emg pose -m <model> --dataset heldout_user     # test = unseen users, seen stages
neuralbench emg pose -m <model> --dataset heldout_stage    # test = seen users, unseen stages
```

- `<model>` is the YAML stem in `neuralbench-repo/neuralbench/models/`, for example `ca_emgmamba_vel` or `ca_emgmamba_vel_newton`.
- Results: `SAVE_DIR/neuralbench.main.Experiment.run,1/<hash dir>/` with `best.ckpt`, `.out`, `.err` and `lightning_logs/version_0/metrics.csv`.
- `test/mae` is in radians; multiply by 57.3 for degrees.
- To evaluate an existing checkpoint, use a YAML with `eval_only` and `pretrained_weights_fname` (see `ca_emgmamba_vel_eval`).

### 2.5 Newton cluster

```bash
srun -p short --pty bash                         # get a compute node; never run on evuser2
module purge
module load anaconda/anaconda-2024.10 cuda/cuda-12.6.0
conda activate challenge_2026
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /lustre/fs1/home/ji045311/challenge_2026/neuroai_jf
git pull --ff-only origin emg-pose-cnn
tmux                                             # the command blocks until jobs finish
neuralbench emg pose -m <model>_newton
```

`_newton` YAMLs carry this `infra:` block (2-GPU DDP version; set both `gpus_per_node` and `tasks_per_node` to 1 for a single GPU):

```yaml
infra:
  gpus_per_node: 2
  tasks_per_node: 2          # one process per GPU; needs slurm_use_srun: true
  cpus_per_task: 10          # keep equal to N_CPUS in config.json
  mem_gb: 64
  timeout_min: 1440
  slurm_use_srun: true
  slurm_additional_parameters:
    exclude: "evc[1-13,15-21,26]"
    mail-type: "END,FAIL"
    mail-user: "ji045311@ucf.edu"
  slurm_setup:
    - "unset OPENBLAS_NUM_THREADS MKL_NUM_THREADS"
    - "export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK"
```

- Do not put `module purge` in `slurm_setup`; the anaconda modulefile loops in a batch shell.
- `data.batch_size` is per device, so 2 GPUs double the effective batch.
- `infra` is not part of the cache key, so changing it does not invalidate finished results.
- Two runs (R4 and the first R1) were killed by the job time limit; raise `timeout_min` for long runs.

### 2.6 Adding a model

1. `neuraltrain-repo/neuraltrain/models/<my_model>.py`: a `BaseBrainModelConfig` subclass whose class name is the YAML `name:`, with `build(n_spatial_locations, n_outputs)`.
2. Append `from . import <my_model> as _<my_model>  # noqa: F401` to `neuraltrain/models/__init__.py`.
3. `neuralbench-repo/neuralbench/models/<my_model>.yaml`:

```yaml
brain_model_config:
  =replace=: true
  name: "MyPose"
delete_checkpoints_on_exit: false   # required, or best.ckpt is deleted
csv_config: {}                       # writes metrics.csv
```

Optional blocks: `trainer_config`, `loss: {name: OhemRegressionLoss | GhmRegressionLoss}`, `lightning_optimizer_config`, `data: {batch_size, min_finite_target_fraction}`.

### 2.7 Submission environment and packaging

```bash
conda create -n compet python=3.12 pip -y && conda activate compet
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
cd ~/Challenge_2026
git clone https://github.com/UCF-ESCAPE-TEAM/2026-competition.git && cd 2026-competition
git remote add upstream https://github.com/neural-interfaces26/2026-competition.git
pip install -U "benchopt>=1.10" && pip install -r requirements.txt
benchopt run tracks/emg_pose -d Simulated -s MeanPose --no-plot     # run from the repo root
```

Then, per model:

1. Extract weights: edit `CKPT_PATH`, `OUT_PATH`, `CONFIG_YAML` in `NIPS_CHALLENGE_2026/prepare_submission/extract_weights_rev1.py` and run it. `CONFIG_YAML` must be the YAML that was actually trained.
2. `submission/<model>/submission.py`: one self-contained file with verbatim copies of the model classes and a unique `Solver.name`.
3. Test and zip:

```bash
bash NIPS_CHALLENGE_2026/shell/run_submissions.sh SUBMISSION_ROOT /path/to/2026-competition [--only model_a,model_b]
```

Zips land in `SUBMISSION_ROOT/zips/<model>.zip`.

### 2.8 Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `No matching distribution found for neuralbench-repo` | `-e` applied to only the first path | One `-e` per path |
| `neuralbench.__file__` in `site-packages` | PyPI copy shadows the fork | Separate envs; uninstall and reinstall with `-e` |
| Bare `KeyError` at start | Key missing from `config.json` | Add all six required keys |
| `MemoryError` importing torch on Newton | On the login node | Use a compute node |
| Job `.err` loops on "conda init" | Modules loaded when `sbatch` ran | `module purge` before `sbatch` |
| Codabench score far above local | Amplitude mismatch, or wrong `CONFIG_YAML` at extraction | Per-window normalisation in the model; re-extract with the trained YAML |
| `load_state_dict` strict error | Class or attribute names differ in the submission copy | Copy classes verbatim |
| Out of memory with ca_emgmamba | Pure-PyTorch scan stores every step for autograd | Install `mamba-ssm`, or lower `d_model`, batch size, or use `precision: 16-mixed` |

---

## Part 3. Where the detailed docs are

In the fork (`emg-pose-cnn`):

- `CLAUDE.md`, `.claude/skills/emg-pose-neuralbench-pipeline/SKILL.md` (full how-to for register, train, extract, submit).
- `tutorial/PROGRESS.md` (team scoreboard and ranked plan, as of 2026-11-02).
- `tutorial/TRANSFORMER_PROGRESS.md`, `tutorial/transformer_pose_models.md`.
- `tutorial/CA_EMGMAMBA_PROGRESS.md` (design decisions; its "untested" status is from 2026-11-06 and is out of date, see 1.5 above).
- `tutorial/neuroai-fork-install-and-update.md`, `tutorial/training_tutorial.md`, `tutorial/cmixup_tutorial.md`.

In `NIPS_CHALLENGE_2026`: `submission/TRANSFORMER_SUBMISSION_TUTORIAL.md`, `prepare_submission/ca_emgmamba/` (generator and strict-load check).

In the claude.ai project under `claude/`: copies of the above plus `environment_setup.md`, `neuralbench_slurm_infra.md`, `slurm_tutorial.md`, `lstm_tutorial.md`, and the model, YAML and submission files.

**Things this file cannot confirm:** whether R3 finished, whether any transformer or EMGFormer config has been trained since Nov 23, and the final leaderboard result. Check the Google Sheet and the repos.

---

## Part 4. Session notes, 2026-12-07 (Claude Code, wenlab-workstation): cross-subject protocol

Goal raised by Jirui: evaluate cross-subject generalisation for the IROS 2027 paper. Train on all training users and stages, early-stop on held-out validation users, test on different held-out users.

### 4.1 Facts checked in `data/Salter2024Emg2pose/emg2pose_metadata.csv`

- 25253 recordings, 29 stages: 23 training stages and 6 held-out stages with zero training users (CountingUpDownFaceSideAway, CountingUpDownFingerWigglingSpreading, FingerFreeform, HandOverHandCountingUpDownFingerWigglingSpreading, HookEmHornsOKScissors, ShakaVulcanPeace).
- Paper split by user, disjoint user sets:

| split | generalization | users | stages | recordings |
|---|---|---|---|---|
| train | none | 158 | 23 | 17136 |
| val | user | 15 | 23 | 1618 |
| val | user_stage | 15 | 6 | 332 |
| test | user | 20 | 23 | 2172 |
| test | user_stage | 20 | 6 | 456 |
| test | stage | 158 | 6 | 3539 |

- `datasets/heldout_user.yaml` filters only the test split, so its val set still contains the 332 `user_stage` recordings (val users on held-out stages).

### 4.2 How dataset variants work

`--dataset <stem>` layers `neuralbench-repo/neuralbench/tasks/emg/pose/datasets/<stem>.yaml` over `tasks/emg/pose/config.yaml`. `data.study` is an ordered chain of event transforms (source, duration filter, `keep_held_out_user_stage_test` QueryEvents, PredefinedSplit); a variant may override any step or append new ones. New `datasets/` files are auto-discovered.

### 4.3 Proposed variants (not yet created as of 2026-12-07)

`datasets/heldout_user_strict.yaml`, the cross-subject protocol (all 23 training stages, held-out-stage recordings dropped from every split):

```yaml
data:
  study:
    keep_held_out_user_stage_test:
      query: "generalization in ['none', 'user']"
```

`datasets/single_stage_heldout_user.yaml`, same users but one stage (one file per stage; only the 23 training stages work):

```yaml
data:
  study:
    keep_single_stage:
      name: QueryEvents
      query: "stage == 'FingerWigglingSpreading'"
    keep_held_out_user_stage_test:
      query: "split != 'test' or generalization == 'user'"
```

Run and verify:

```bash
neuralbench emg pose -m <model> --dataset heldout_user_strict --debug   # "Dataset summary": train only none, val/test only user
neuralbench emg pose -m <model> --dataset heldout_user_strict
```

### 4.4 Why nothing else is needed

- **No re-prepare.** The feature cache (`EmgExtractor._get_data`, 413 GB in CACHE_DIR) is keyed per recording, with the StandardScaler fit per recording, so variants that only filter or relabel the events table reuse it. Only the experiment hash and result directory change. Re-extraction happens only if an extractor setting changes (`scaler`, `frequency`, `filter`, `picks`).
- **No new model YAML.** `-m` (model) and `--dataset` (split) are independent layers. Create a new model YAML only for different hyper-parameters (patience, epochs, batch) or use the existing `_newton` variants on the cluster.

### 4.5 Reporting guidance for the paper

Report per-subject MAE (`mae_subject_mean`, `mae_subject_std` are already logged). State that val and test are both held-out users. Expect about 12 degrees for CaEmgMamba held-out-user against about 17 on `user_stage`. A k-fold over users (PredefinedSplit with a `user_index` test query) is the extension if tighter error bars are wanted. Per-window normalisation inside the model remains mandatory.

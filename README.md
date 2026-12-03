# On-Policy Distillation vs. Reinforcement Learning: A Comparative Analysis of LLM Post-Training Across Tasks

**Authors:** Taeyoon Kwon, Guohao Dai

Code for the CSCE 642 (Deep Reinforcement Learning) course project. We compare three ways of post-training a 1.7B
student policy on its own samples, which differ mainly in the reward:

- RLVR: a verifiable task reward.
- RLHF: a frozen reward model.
- OPD: on-policy distillation, where the per-token reward is log pi_teacher - log pi_student.

We also test two combinations of OPD and RLVR: sequential stages (OPD then RLVR, or RLVR then OPD) and a joint loss.
Runs start from both a post-trained and a base student, on a mixed set of conventional LLM tasks and LLM agent tasks
(FrozenLake, Sokoban, a tool-using safety agent), and on open-ended prompts.

Everything runs on a Slurm cluster through [verl](https://github.com/volcengine/verl) @ `76e837e0`, used
unmodified. Result files are not part of this repository.

## Layout

| Path | Contents |
|---|---|
| `config/paths.env.example` | every machine-specific location; copy to `config/paths.env` (gitignored) and `source` it |
| `config/models.json` | pinned models (student, base, teachers, reward model, judges) with HF revisions |
| `config/runs.json` | registry of the 22 training runs in the report (appendix pilots excluded) |
| `rlcourse/` | experiment code (on `PYTHONPATH`) |
| `rlcourse/rlc_rewards.py` | RLVR / RLVR+format-bonus / OPD (logging) / reward-model reward functions |
| `rlcourse/puzzle_loop_v2.py`, `rlcourse/safety/` | multi-turn agent loops (FrozenLake/Sokoban; AgentDoG tool agent with seccomp sandbox) |
| `rlcourse/mixed_config.py`, `rlcourse/run_config.py` | verl overrides shared by all runs, and per-run overrides from the registry |
| `rlcourse/{science,instruct,safety,openended}/` | per-task data builders, verifiers, test-set scorers and judges |
| `rlcourse/eval/` | test generation (vLLM), puzzle scoring, result tables, combination analysis, failure analysis, OPD KL/entropy check |
| `lib/` | shared modules: math verifier (`task_reward.py`, `agent_post_training/`), puzzle generator and scorer, upstream dataset builders |
| `scripts/` | the reproduction pipeline in seven steps (`0_setup.sh` … `6_reports.sh`), built on `launch/` |
| `launch/` | Slurm launchers and the CPU pipeline scripts (all read `config/paths.env`) |
| `report/make_figures.py` | all report figures, from the run and evaluation files |
| `setup/` | environment, external code, overlays and model downloads |

## Setup

1. **Configure paths.** `cp config/paths.env.example config/paths.env`, fill in every path, then
   `source config/paths.env`. Every command below assumes this has been done. The launchers carry no Slurm account,
   partition or GPU type: set `SBATCH_ACCOUNT`, `SBATCH_PARTITION` and, optionally, `RLC_GPU_TYPE` there.
2. **Python environments.**
   - Training, generation and scoring use Python 3.12 with the packages pinned in `setup/requirements-train.txt`
     (torch 2.13 + CUDA 13, vLLM 0.29, transformers 5.12, ray 2.55). Set `RLC_PY` to its interpreter.
   - AgentHarm runs the `inspect` CLI from a separate env, `setup/requirements-agentharm.txt`. Set `RLC_INSPECT_BIN`.
   - Figures need matplotlib, `setup/requirements-plots.txt`. Set `RLC_PLOT_PY`.
3. **External code.** `setup/fetch_external.sh` clones verl @ `76e837e0` and RAGEN @ `9d021fc7`.
   `setup/install_overlays.sh` installs the pinned instruction-following checkers, NLTK data and puzzle environments
   as `--no-deps` overlays.
4. **Models.** `$RLC_PY setup/download_models.py` downloads the models and HF datasets. Then
   `launch/prepare_base_model.sh` builds the base student: base weights with the post-trained model's config,
   tokenizer and chat template.
5. **Frozen upstream datasets.** These go in `$RLC_ROOT/datasets`:
   - `math5k_20261113_v3`, `math_eval_20261113_v1` (MATH-500, AIME 2024);
   - `science_prompts_20261113_v1` (GPQA-Diamond);
   - `puzzles_20261113_v1` (FrozenLake/Sokoban maps);
   - `ultrafeedback_binarized_20261130` (HuggingFaceH4/ultrafeedback_binarized @ `3949bf5f`);
   - `arena_hard_v2_20261130` (HF lmarena-ai/arena-hard-auto @ `15f3746e` and GitHub lmarena/arena-hard-auto @
     `48e797c1`, under `hf/` and `github/`).

   They came as a frozen bundle with a `FILE_MANIFEST.json` of SHA-256 hashes. The builders are in `lib/`:
   - `build_math_dataset_v3.py`, `prepare_math_eval.py`;
   - `build_science_prompts.py`;
   - `puzzle_instances.py` + `convert_puzzle_dataset.py`;
   - `acquire_assets.py`.

   Each output's manifest records the builder's hash. UltraFeedback and Arena-Hard were downloaded directly at the
   revisions above. `setup/fetch_alpacaeval.sh` fetches the AlpacaEval 2.0 instructions and judge template into
   `$RLC_ALPACAEVAL_RAW`.
6. **Safety-agent data.** This is built outside this repository. Set `RLC_AGENTDOG_DATA` to the directory with
   `agentdog_rl_{train,val}_nodefect.parquet` and `agentdog_rl_tasks.sqlite`. Set `RLC_AGENTHARM_DATA` to the
   AgentHarm benchmark files.

`scripts/0_setup.sh` runs steps 3 and 4 and the AlpacaEval download of step 5. The frozen datasets (step 5) and the
safety-agent data (step 6) must be put in place by hand.

Tests (CPU, about 1 minute; tests that need artifacts that are missing are skipped):

```bash
(cd rlcourse && $RLC_PY -m pytest -p no:cacheprovider safety/tests)
(cd rlcourse/instruct && $RLC_PY -m pytest -p no:cacheprovider tests)
(cd rlcourse/science && PYTHONPATH=$RLC_VERL_DIR:$PYTHONPATH $RLC_PY -m pytest -p no:cacheprovider tests)
(cd lib && PYTHONPATH=$RLC_VERL_DIR:$PYTHONPATH $RLC_PY -m pytest -p no:cacheprovider test_score_puzzle_episodes_v2.py test_math_reward.py)
```

## Reproducing the report

`scripts/` runs the whole pipeline in seven steps. A step submits its Slurm jobs (or runs on the CPU) and returns;
start the next step after the previous step's jobs have finished (`squeue -u $USER`). A step refuses to start while
jobs of the previous step, or of its own, are still queued, or when `squeue` does not answer (`FORCE=1` overrides
this). The scripts source `config/paths.env` themselves unless the shell already did.

Nothing is ever overwritten. Steps 2–5 skip every output that exists, including the output or log of a failed job,
and steps 1 and 6 refuse an existing output. To redo a failed job, rename its output directory and log with a
`_FAILED_<reason>` suffix and rerun the step; renamed directories are ignored.

| Step | Command | What it does | Resources |
|---|---|---|---|
| 0 | `scripts/0_setup.sh` | external code, overlays, models and datasets, AlpacaEval files, base student | login node, network |
| 1 | `scripts/1_build_data.sh` | every training and test input, into `$RLC_EXP` | CPU, minutes |
| 2 | `scripts/2_train.sh [run ...]` | the 22 training runs, each exported at step 250 | 4 GPUs per run, about 1 hour each |
| 3 | `scripts/3_eval.sh [model ...]` | test generations: 24 models sampled, the 3 RLVR seeds greedy | 10 jobs per model (greedy 8), 1–2 GPUs each |
| 4 | `scripts/4_score_judge.sh` | scoring; AlpacaEval and Arena-Hard judging | 1 CPU job; 15 jobs of 1 GPU; 9 jobs of 2 GPUs |
| 5 | `scripts/5_analyses.sh` | failure analysis; OPD reverse KL and entropy check | 4 jobs of 2 GPUs; 2 jobs of 1 GPU |
| 6 | `scripts/6_reports.sh` | the reports behind every table, and all figures | CPU, minutes |

`$RLC_EXP` is the experiment root (`$RLC_ROOT/mixed_20261128_v1` in the report); point it to a new directory for a fresh
reproduction. The steps call the launchers in `launch/`, which can also be used directly for a single run or model.
Launchers check that their GPUs are idle and record the host, code commit and arguments. The rest of this section
describes what each step runs.

### Step 1. Data

`scripts/1_build_data.sh` runs `launch/build_data.sh $RLC_EXP`, which builds:
- the per-task pools (`science/`, `instruct/`, `safety/`);
- the mixed training set `data_v1/` (5,000 train and 300 dev tasks, evenly over six tasks);
- the puzzle tests `puzzle_eval_v1/` (500 unseen maps per puzzle at horizons 10/20/40);
- the IFEval/IFBench test prompts;
- the AlpacaEval and Arena-Hard prompts;
- the open-ended training set `data_openended_v1/` (5,000 UltraFeedback prompts without test overlap).

### Step 2. Training

`scripts/2_train.sh` calls `launch/submit_train.sh <run>` for every run in `config/runs.json`. Each call trains the
run and then exports step 250 to `$RLC_EXP/exports/<run>`. Runs that start from another run's export
(`init: export:<run>`) are submitted with a Slurm dependency on that export job. Those are the RLVR→OPD runs and the
base OPD→RLVR runs.

The settings shared by all runs are in `rlcourse/mixed_config.py`:
- 250 updates of 20 prompts × 4 rollouts;
- learning rate 1e-6, seed 42;
- 2,048 response tokens, temperature 1.0;
- GRPO with KL 0.001 for RLVR and RLHF;
- OPD: k1 per-token reward, no KL.

| Report | Runs |
|---|---|
| Section 4.1, post-trained start | `rlvr_s42_v2`, `rm_s42_v2`, `opd_s42_v2`, `opd_t14b_s42_v1` |
| Section 4.1, open-ended | `oe_opd_t8b_s42_v1`, `oe_opd_t14b_s42_v1`, `oe_rm_s42_v1`, `oe_opd_t{8,14}b_lr5e-6_s42_v1` |
| Section 4.2, base start | `base_rlvr_fmt_s42_v1`, `base_rm_s42_v1`, `base_opd_t8b_s42_v1`, `base_opd_t14b_s42_v1` |
| Section 5, combinations | `rlvr2opd_t{8,14}b_s42_v1`, `opdtask_l01_t{8,14}b_s42_v1`, `base_opd_t{8,14}b2rlvr_s42_v1`, `base_joint_l01_t14b_s42_v1` |
| Limitations, seeds | `rlvr_h20_s43_v1`, `rlvr_h20_s44_v1` (with `rlvr_s42_v2`) |

`python rlcourse/run_config.py <run> --compare <recorded overrides.json> --map <old rlc_rewards.py path>=<new path>`
checks a registry entry against the overrides a run recorded. The recorded files contain the absolute path of the
reward file, so `--map` is needed for the paths to match. When a recorded file repeats a key, the last value wins,
as in Hydra.

### Step 3. Test generation

`scripts/3_eval.sh` calls `launch/submit_eval.sh` for:
- the post-trained student, both teachers, the base student;
- every run except the RLVR seeds 43/44.

It then evaluates RLVR seeds 42/43/44 with greedy decoding for the Limitations. The model paths and revision labels
come from `config/models.json`.

```bash
scripts/3_eval.sh rlvr_s42_v2 teacher14b          # selected models only
GREEDY=1 scripts/3_eval.sh rlvr_h20_s43_v1        # greedy decoding
launch/submit_eval.sh <name> <model dir> <model id> <revision> [big]    # any other model
```

The report protocol samples at the training temperature (1.0, top-p 1.0). Samples per prompt are 16 for AIME, 4 for
MATH-500 and GPQA, and 1 elsewhere. The jobs cover:
- MATH-500, AIME 2024, GPQA-Diamond, IFEval and IFBench (32K-token cap; a truncated response counts as wrong);
- AlpacaEval and Arena-Hard generations;
- AgentDojo and AgentHarm (the AgentHarm judge is gemma-4-31B);
- the puzzle tests, run through the training agent loop in verl val-only mode.

Both teachers run AgentHarm and the puzzle tests on 2 GPUs (`big`). Outputs go to `$RLC_EXP/evaluations_t1/<name>`
(greedy: `$RLC_EXP/evaluations/<name>`) and `$RLC_EXP/openended/gen{,_arenahard}_t1/<name>`.

### Step 4. Scoring and judging

`scripts/4_score_judge.sh` submits three kinds of jobs:
- **Scoring.** One CPU job runs `launch/score_eval.sh` on every evaluation directory. The scores go next to the
  generations.
- **AlpacaEval.** `launch/judge_alpacaeval.sbatch` judges the 15 post-trained-start and open-ended models against the
  post-trained student with gemma-4-31B, in both orders.
- **Arena-Hard.** `launch/judge_arenahard.sbatch` runs DeepSeek-V4-Flash on 2 GPUs, 3 pairs per job. It judges every
  evaluated model against the post-trained student's `gen_arenahard_t1/student`, written to
  `$RLC_EXP/openended/judge_arenahard_ds_t1/<m>_vs_student`. It also judges the open-ended OPD runs against open-ended
  RLHF (`<m>_vs_oe_rm`, in `t1_arenahard_v1`). An item whose judgment cannot be parsed is left out of the win rate
  (`arena_hard.py score` reports the count).

### Step 5. Analyses

`scripts/5_analyses.sh` runs two analyses:
- **Failure analysis (`fig_failure`).** The script builds the failure items (CPU, seconds): 60 failed test items per
  model and test, 20% repeated to measure judge self-agreement. It splits them into 4 shards and judges each shard
  with DeepSeek-V4-Flash (`launch/failure_analysis.sbatch`).
- **OPD reverse KL and entropy on open-ended prompts (Section 4.1, `fig_entropy`).** `launch/opd_kl_check.sbatch`
  runs twice. The first run measures the default students (`reports/opd_kl/opd_kl_check_v1`). The second adds the
  teachers as students, which gives the teacher entropy lines (`reports/opd_kl/opd_entropy_check_v1`).

### Step 6. Reports and figures

`scripts/6_reports.sh` first merges the failure-analysis shards (`reports/failure_analysis/summary_v1`). It then runs
`launch/make_reports.sh` (default `$RLC_EXP/reports_repro`) and `launch/make_figures.sh` (default
`$RLC_EXP/figures_repro`).

| Report | Source |
|---|---|
| Table 1 and appendix main table | `t1_main_v1` (paired bootstrap vs the student, 2,000 reps) |
| combination tables; daggers (difference vs RLVR) | `t1_vs_rlvr_v1`, `t1_combination_analysis_v1` (stuck Sokoban episodes) |
| base-start table (stuck Sokoban 330 / 33 / 297) | `t1_main_base_v1`, `t1_combination_base_v1` |
| open-ended table | `t1_alpacaeval_v1`, `t1_arenahard_v1`, `t1_arenahard_base_v1` |
| Limitations: RLVR Sokoban 24–29% over 3 seeds | `rlvr_3seeds_greedy_v1` |
| all figures (`fig_puzzles`, `fig_failure`, `fig_horizon`, `fig_training`, `fig_rlhf`, `fig_entropy`) | `report/make_figures.py`, which writes every plotted number to `figures_data.json` |

## Reproduction checks

The refactored code was checked against the original runs:
- `run_config.py` regenerates the recorded verl overrides of all 22 runs exactly.
- `puzzle_eval_overrides.sh` regenerates the recorded puzzle-test overrides exactly.
- `make_reports.sh` reproduces the recorded reports from the recorded scores and judgments. `t1_main_v1`,
  `t1_vs_rlvr_v1`, `t1_combination_analysis_v1`, `t1_arenahard_v1` and `t1_arenahard_base_v1` are byte-identical.
  `t1_alpacaeval_v1` has identical values but a different key order.
- The failure-analysis summary is identical.
- `build_data.sh` rebuilds every training and test input byte-identically: the per-task pools, `data_v1`, the
  puzzle tests, the IFEval/IFBench/AlpacaEval/Arena-Hard prompts and `data_openended_v1`.
- Rescoring recorded training generations with `rlc_rewards.py` gives the recorded rewards (764 single-turn
  samples checked).
- `make_figures.py` reproduces the report's `figures_data.json` exactly. The teacher entropy lines are read
  unrounded from the OPD check (0.5348 and 0.5931 instead of 0.535 and 0.593).
- In the overrides checks, "exactly" means after mapping the reward-file path (`--map`). For the teachers,
  `submit_eval.sh big` also sets `trainer.n_gpus_per_node=2`.
- `scripts/` was run end to end with a stub `sbatch` that records the submissions instead of running them:
  - Step 2 submits the 22 runs with the right export dependencies.
  - Step 3 submits the 27 recorded evaluations with the recorded GPU counts and puzzle overrides.
  - Step 4 submits the recorded 15 AlpacaEval and 27 Arena-Hard judgments.
  - Step 5 builds byte-identical failure items.
  - Step 6, run on the recorded judgments, reproduces the failure summary, the reports and `figures_data.json`.

## Known gaps

- **Base OPD students on MATH-500 (report 7.1 and 0.8).** These models almost never stop generating, so their
  MATH-500 generation hits the 8-hour job limit. In the recorded runs it was generated in 4 strided shards (`items[i::4]`,
  one `gen_single.sbatch` job each) and scored per shard (`score_local_v2.py`). `rlcourse/eval/sum_shard_scores.py`
  sums correct over all 2,000 samples (141 and 16 correct). `t1_main_base_v1` therefore shows "—" for these two
  cells. `scripts/3_eval.sh` gives these two models a 24-hour limit instead, so a reproduction needs no split.
  The base OPD-8B→RLVR model has the same problem: its recorded MATH-500 generation stopped at the 8-hour limit
  (1,860 of 2,000 samples) and was not scored. The report does not include that cell; `scripts/3_eval.sh` gives this
  model 24 hours too.
- **Appendix pilots and LaTeX tables.** The pilots in the appendix table (learning rate, distillation loss and 4B
  student, `runs/{lrpilot,losspilot,sizepilot}`) are not in `config/runs.json` and were not ported. Their dev-set
  KL checks used `rlcourse/eval/opd_kl_check.py --dev-only`. The report's `.tex` table files are not generated here;
  their numbers come from the reports listed above.
- **AIME 2024 source parquet.** `prepare_math_eval.py` reads `aime2024_test_source.parquet`. Its builder is not in
  this repository; the file is part of the frozen dataset bundle.
- **One seed per configuration.** Seeds 43/44 exist only for RLVR.
- **Code versions.** The runs used slightly different code versions; the run's `provenance.txt` records file
  hashes. Later changes only added the format-bonus reward and relabelled a puzzle end reason, without changing any
  reward or success.

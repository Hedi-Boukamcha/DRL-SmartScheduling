# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Deep Reinforcement Learning framework for **scheduling, reconfiguration and maintenance** in a Reconfigurable Manufacturing System (RMS). The goal is to minimize total tardiness cost by training **three** PPO agents that dynamically decide:

1. **RCF** — when/how to switch machine configurations (modes),
2. **SCD** — which job to run next,
3. **MNT** — when and where to perform preventive / corrective maintenance.

The maintenance design follows `Notes_Agent_Maintenance_v4.docx`. The original Section 4.4 stochastic mode-unavailability mechanism (exogenously sampled breakdown windows) has been **replaced** by an endogenous RUL (Remaining Useful Life) model driven by the MNT agent.

## Environment setup and training

- Dependencies: Python + `pandas==2.2.2`, `ray==2.37.0`, `torch==2.5.0`, `pettingzoo`, `tqdm`, `pyarrow`, `scikit-image`, `dm_tree`, `typer` (see `requirement.txt`). A local venv lives in `myenv/`.
- Run PPO training from any working directory — the script prepends the repo root to `sys.path`:
  ```bash
  python training/PPO_training_rllib.py \
      --num-env-runners 2 --train-batch-size 512 --gamma 0.98 \
      --learning-rate-rcf 1e-5 --learning-rate-scd 1e-6 --learning-rate-mnt 1e-5 \
      --rul-init 20 --degradation-prob 0.5 --tau-maint 5 \
      --cm-cost 1.5 --cbm-cost 0.5 --mnt-threshold-pct 0.3 \
      --fcnet-hiddens 100 100 100 --prefix-results <run_name>
  ```
- `PPO_training_rllib.py` and `PPO_training_rllib_action_mask.py` are twin entry points. The `_action_mask` variant imports `environment.env.RMS_env_with_action_mask` (not present in `environment/env/`) and applies masking in the SCD model's forward as well — only use it if that module has been restored. It has **not** been updated for the MNT agent.
- Training expects instance CSVs at `instances/80_train_instance_per_type{,_metadata}.csv` (training) and `instances/20_test_instance_per_type{,_metadata}.csv` (eval). The `final_system_times_*.csv` file is no longer needed (Section 4.4 mechanism gone).
- For the Digital Research Alliance of Canada (ex-Compute Canada) cluster, submit `scripts/train.slurm`. See the script header for the three placeholders to edit (account, email, venv path).
- The script silences TF/CUDA warning noise via env vars set before any heavy import (`TF_CPP_MIN_LOG_LEVEL=3`, `PYTHONWARNINGS=ignore`, `GRPC_VERBOSITY=ERROR`).
- There is no test suite, lint config, or build step in this repo. A quick smoke check: import `environment.env.RMS_env`, run `env.reset(seed=0)`, then walk `env.agent_iter()` for a few hundred steps with random actions.

## Architecture

### Multi-agent AEC environment (`environment/`)

`environment/env/RMS_env.py` defines `RMSEnv` (PettingZoo `AECEnv`) with **three** turn-based agents:

- **RCF** (reconfiguration): picks one of 4 strategies to choose the next machine mode. Obs shape `(20,)` + `action_mask(4,)`. Action space `Discrete(4)`.
- **SCD** (scheduling): picks one of 8 strategies to select the next job from the current mode's buffer. Obs shape `(31,)` + `action_mask(8,)`. Action space `Discrete(8)`.
- **MNT** (maintenance, new in v4): per-couple binary decisions over a padded `m_max·X_max = 400` grid. Obs shape `(580,)` + `action_mask(400,)` + `force_mask(400,)`. Action space `MultiBinary(400)`.

The MNT agent is driven by a **custom action distribution** `BernoulliMNT` (in `training/custom_dist_mnt.py`) — independent Bernoulli over the 400 logits, with `force_mask` ORed in (logit → +1e9, sigmoid → 1) and `action_mask` zeroing out invalid positions (logit → −1e9, sigmoid → 0).

### RUL state (`environment/components/RUL.py`)

A small class holding the `m × X` integer matrix `RUL[i][k]`:

- `step_on_completion(i, k)` decrements `RUL[i][k]` by 1 with probability `p` (Markov degradation, `Notes_Agent_Maintenance_v4.docx §2.2`).
- `reset_couple(i, k)` restores it to `rul_init` (maintenance action).
- `min_per_mode()` → vector used for `RCF.fr5_k = min_i RUL[i][k]` and for the RUL-based "off buffers" mask.
- `blocked_modes()` → modes where some machine has `RUL == 0`.
- `is_broken_on_active(active_mode)` → list of machines i with `RUL[i][active_mode] == 0` — feeds the `force_mask` for forced corrective MNT.

The RNG is seeded from `env.reset(seed)` for reproducibility.

### Agent-selection cycle (updated for MNT)

The flow lives at the bottom of `step()`. The new AEC cycle is:

```
RCF → SCD → MNT_judgment? → (MNT) → RCF_judgment? → ...
                YES               YES
                 │                 │
                 ▼                 ▼
              perform MNT       go to RCF
              then RCF_jud      else stay on SCD
                NO
                 ▼
              RCF_judgment? (skip MNT)
```

- **After RCF**: `agent_selection = SCD`.
- **After SCD**: `maintenance_judgment()` fires iff `(self.RMS.rul.matrix <= self.mnt_threshold).any()` where `mnt_threshold = mnt_threshold_pct · rul_init`. If true → MNT. Otherwise check `reconfiguration_judgment(...)` → RCF if true, else SCD.
- **After MNT**: same `reconfiguration_judgment` check → RCF or SCD.
- A broken couple on the active mode (`RUL[i*][current_mode] == 0`) **always** trips `maintenance_judgment` (since `0 ≤ threshold`), which causes MNT to run with a force mask. `reconfiguration_judgment` also fires on the post-MNT state if blocking persists.

### Forced corrective maintenance

`_get_mnt_action_mask()` returns different masks depending on whether the line is broken on the active mode:

- **Normal mode** (no broken couple): `action_mask[i, k] = 1` for all valid `(i, k)` with `i < m` and `k < X`. MNT agent is free to choose any couple to maintain (preventive or no-op).
- **Forced corrective mode** (any `RUL[i*][current_mode] == 0`): `action_mask` is `1` **only** on the broken couples `(i*, current_mode)`; every other couple is masked off. The `force_mask` also sets those same bits to 1. The custom distribution combines both to guarantee that exactly the broken couples are maintained — preventive maintenance on other couples is explicitly disallowed in this special case.

### Observations and rewards

- `RMS.get_observation(agent, system_time, current_mode)` builds the per-agent feature vector. Features are min-max scaled using **hardcoded** global min/max dicts on `RMS` (`global_minimums_RCF/SCD`, `global_maximums_RCF/SCD`); `RMS_env.observe` then clips RCF/SCD to `[0, 1]`. MNT obs is NOT clipped (the −1 sentinel for padded positions must survive). Changing the feature set requires updating both the scaling dicts and the Dict observation space shapes declared in `RMSEnv.__init__` and the Ray policy config.
- **RCF feature set**: per-buffer `ft1..ft4` (length, sum of overdue penalties, mean overdue penalty, mean safe time) **plus** `ft5_k = min_i RUL[i][k]` (the RUL-based proxy that replaces the old `time_to_break` feature). Aggregated as `(max, min, mean, stdev)` across modes → 5 × 4 = **20 values**.
- **SCD feature set**: unchanged — 31 dims.
- **MNT feature set** (`_get_observation_mnt`, padded to `m_max=X_max=20`): `fm1` mode one-hot (20) | `fm2` RUL matrix flattened (400, −1 sentinel) | `fm3..fm5` per-machine WIP stats (60) | `fm6..fm8` per-mode buffer stats (60) | `mask_machines` (20) | `mask_modes` (20). Total = **580**.
- **Rewards**:
  - `compute_scheduling_agent_reward(start, end)` penalises tardiness in current buffer + WIP over the scheduling interval.
  - `compute_reconfiguration_agent_reward(start, end, chosen_mode)` penalises tardiness in BF/WIP/FNS over the reconfiguration interval. The Section-4.4 breakdown malus/bonus terms have been removed.
  - `compute_maintenance_agent_reward(start, end, Δ_max)` returns `-(1/Δ_max) · (TP_BF + TP_WIP + TP_FNS)` (delay component). The MNT step also accumulates per-couple cost: `-CM` per forced corrective (scenario B) and `-RUL[i][k] · CBM` per preventive (scenario C), summed into the total MNT reward.
  - All three rewards share a `_interval_tardiness(start, end)` helper that iterates `WIP + FNS + every buffer`.

### Per-completion RUL accounting

`_decrement_rul_for_completions(mode)` is the doc-faithful implementation of `Notes_Agent_Maintenance_v4.docx §2.2`: for each `(job, machine i)` whose `completion_times[i]` falls in `(self.last_rul_eval_time, self.system_time]`, fire one `Bernoulli(p)` trial on `RUL[i][mode]`. The cursor `last_rul_eval_time` is advanced to `system_time` after every call so completions are never double-counted.

Call sites:
- **SCD branch**: after `system_time = completion_times[0]` of the newly-picked job (charges any in-flight completions in the new interval to the current mode).
- **RCF branch**: after the WIP→FNS drain, **before** `current_mode` flips and before `finished_jobs` is cleared (the final drain is therefore charged to the OLD mode).
- **MNT branch (option b, per-machine freeze)**: after `system_time` is advanced by `Δ_max`. Catches completions on **non-maintained** machines that happen during the freeze window. Maintained machines have their in-flight `completion_times[i]` shifted out of the window by the freeze.

### Per-machine maintenance freeze (MNT step, option b)

`_apply_per_machine_freeze(start_t, delta_per_machine)` reschedules every WIP job under three cases per `(job, machine i)`:

- **done before freeze** (`old_ct[i] ≤ start_t`): unchanged.
- **in progress at start_t** (`old_ct[i] − op[i] < start_t < old_ct[i]`): pause + resume → `new_ct[i] = old_ct[i] + delta_per_machine[i]`.
- **not yet started** (`old_ct[i] − op[i] ≥ start_t`): re-schedule with `earliest_start = max(machine_avail[i], prev_ct, start_t + delta_per_machine[i])` and `new_ct[i] = earliest_start + op[i]`.

The recompute walks WIP in original SCD-pick order and propagates per-machine FIFO + flow-shop precedence, so a delay on machine 1 ripples to machines 2..m-1 of the same job and to subsequent WIP jobs on machine 1. `machine.available_time` is synced to the post-recompute schedule. Non-maintained machines (`delta_per_machine[i] = 0`) keep working — the freeze is strictly per-machine, not whole-line (this is a deliberate **departure** from the doc's whole-line semantic).

### End-to-end environment flow

The env follows the PettingZoo AEC contract: at each tick the driver calls `env.last()` → `env.step(action)`, and `agent_selection` advances deterministically. A full episode looks like this:

**1. `reset(seed, options)` — loading one instance**
- Picks the next row from `instances_data` (`executed_instances++`, wraps when exhausted) and reads `n`, `m`, `X`, `start`, `end`.
- Builds a fresh `RMS(job_buffers=[[] for _ in range(X)], device_layer=[Machine(i, IDLE, 0, 60) for i in range(m)])`.
- Instantiates `RMS.rul = RUL(m, X, rul_init, p, rng)` seeded from `seed`. Sets `global_maximums_RCF['ft5'] = rul_init`.
- Slices the jobs CSV via `[start:end]`, adds an `arrived` column, and admits any job with `arrival time <= 0` into the mode-indexed buffer (`job_buffers[row.X]`).
- Resets `system_time=0`, `current_mode=0`, `jobs_processed_in_current_mode=0`, `first_step=True`, `last_rul_eval_time=0`, `agent_selection='RCF'`.
- Resets **all three** per-episode reward lists (`list_of_RCF_rewards`, `list_of_SCD_rewards`, `list_of_MNT_rewards`) and the accumulators — these used to leak across episodes pre-MNT.

**2. First RCF tick (`first_step=True`)**
- Action is interpreted as one of the 4 reconfiguration strategies; `buffer_off_index_list` is the set of *empty* buffers.
- `RMS.generate_reconfiguration(strategy, system_time, off_buffers)` returns the selected mode (strategies 0–3 unchanged from the original article). If the top-ranked buffer is blocked, a counter `buffer_selected_blocked` is incremented but a non-blocked fallback is still returned.
- All `m` machines have their `currentMode` set to the chosen mode; `current_mode` is updated; `system_time` jumps to `setupTime`. The RCF reward for this step is **hard-coded to 0**.
- `first_step=False`; `agent_selection = 'SCD'` (per the new AEC flow; no MNT after the first RCF).

**3. SCD tick**
- Saves `start_scheduling_time = system_time`. Picks a job via one of strategies 0–7. Computes flow-shop completion times. Updates each machine's `available_time` and the job's `completion_times`. Moves the job from buffer → WIP. Advances `system_time = completion_times[0]`.
- Calls `_decrement_rul_for_completions(current_mode)` to audit RUL for completions in `(last_rul_eval_time, system_time]`.
- Computes SCD reward over `[start, end]`. Updates `total_tardiness_cost`. Drains WIP→FNS for any job whose `completion_times[-1] ≤ system_time`. Admits any newly-arrived job.

**4. Maintenance judgment, then optional MNT tick**
- After every SCD tick, `maintenance_judgment()` checks `(RUL.matrix <= mnt_threshold).any()`. If true → `agent_selection = 'MNT'`. Otherwise the reconfiguration judgment fires next (see step 6).
- The MNT step (when called): decodes the `MultiBinary(400)` action, ANDs with `action_mask`, ORs with `force_mask`. For each retained `(i, k)`: accumulates scenario B/C cost, resets `RUL[i][k]`. Computes `delta_per_machine[i]` as `max_k (rul_init − RUL[i][k]) · τ` over the chosen couples on machine `i` (0 if none). `Δ_max = max_i delta_per_machine[i]` drives `system_time` advancement.
- If `Δ_max > 0`: applies the per-machine freeze, advances `system_time`, then calls `_decrement_rul_for_completions(current_mode)` to charge non-maintained-machine completions inside the freeze window.
- Computes MNT reward = `−Σ scenario_costs + delay_penalty`. Migrates any newly-completed WIP → FNS.

**5. Reconfiguration judgment**
After the MNT tick (or after SCD if MNT was skipped), `reconfiguration_judgment(...)` flips to `'RCF'` if any of:
- the **active mode has a broken machine** (`len(RMS.rul.is_broken_on_active(current_mode)) > 0`, from `Notes_Agent_Maintenance_v4.docx §4.2`),
- the current buffer is empty,
- there are no overdue jobs (`dueDate < system_time`) left in the current buffer,
- `jobs_processed_in_current_mode ≥ njud` (where `njud = max(nprc, round(n / (X · nrm)))`) AND the current buffer's mean overdue penalty is below the 70th percentile across buffers.

Otherwise control returns to SCD.

**6. Subsequent RCF ticks**
- `system_time = max(job.completion_times[-1] for job in WIP) + setupTime` if WIP is non-empty; otherwise just `system_time += setupTime` (the new AEC flow allows RCF to be reached with empty WIP).
- Empty buffers and RUL-blocked modes are combined into `off_buffers = empty_buffers ∪ rul.blocked_modes()`. **Deadlock escape**: if every buffer is in `off_buffers`, free the first RUL-blocked but non-empty buffer (the upcoming MNT tick will clear its blocking).
- Choose the new mode via the same `generate_reconfiguration` strategies. Compute the RCF reward (base `−(1/Δ) · (TP_BF + TP_WIP + TP_FNS)`; the Section-4.4 malus/bonus terms are gone). Drain WIP→FNS, assert `len(WIP) == 0`, call `_decrement_rul_for_completions(current_mode)` (charged to the OLD mode), clear `finished_jobs`, flip `current_mode`, admit new arrivals.

**7. Per-step termination and time advancement**
- If every buffer is empty:
  - If some CSV jobs still have `arrived==0`: take the next 10 by arrival time, admit them, push `system_time = max(arrival time)`, force `agent_selection='RCF'`, print `"avancer le temps pour les jobs non arrivés"`.
  - Otherwise: set `terminations[agent]=True` for all three agents, fast-forward `system_time` to the last WIP completion, flush WIP→FNS. Episode ends.
- `_accumulate_rewards()` is called at the end of every `step` so `env.last()` returns the correct cumulative reward for the next agent.

### Agent interaction loop (driver side)

```python
env.reset(seed=...)
for agent in env.agent_iter():                       # yields 'RCF' | 'SCD' | 'MNT'
    obs, reward, termination, truncation, info = env.last()
    if termination or truncation:
        action = None
    else:
        policy = algo.get_policy(agent)              # one policy per agent_id
        obs_wrapped = {"observation": obs["observation"], "action_mask": obs["action_mask"]}
        if agent == "MNT":
            obs_wrapped["force_mask"] = obs["force_mask"]   # extra key for MNT
        action, _, _ = policy.compute_single_action(obs_wrapped, explore=False)
    env.step(action)
# Episode-level metrics: env.total_tardiness_cost, env.list_of_RCF_rewards,
# env.list_of_SCD_rewards, env.list_of_MNT_rewards
```

RLlib's `PettingZooEnv` wraps this loop internally during training; the explicit inference loop at the bottom of `PPO_training_rllib.py` uses it directly for per-epoch evaluation.

### Training (`training/`)

`PPO_training_rllib.py` wires the env to Ray RLlib 2.37 **old API stack** (`api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)`). Key points:

- Three custom `TorchModelV2` classes (`CustomModelRCF`, `CustomModelSCD`, `CustomModelMNT`) all share a 3-hidden-layer MLP backbone (default `100, 100, 100`). RCF adds `-1e9 · (1 - action_mask)` to logits; SCD builds the mask but does **not** apply it in `PPO_training_rllib.py` (legacy `masked_logits = logits` line); MNT returns raw logits and lets the `BernoulliMNT` distribution apply both `force_mask` (+1e9) and `action_mask` (−1e9) before sampling.
- A custom action distribution `BernoulliMNT` (`training/custom_dist_mnt.py`) is registered under `"bernoulli_mnt"` via `ModelCatalog.register_custom_action_dist`. The MNT policy config has `"custom_action_dist": "bernoulli_mnt"`. **Important**: `BernoulliMNT.required_model_output_shape` returns a scalar int (not a 1-tuple), otherwise RLlib passes `num_outputs=(400,)` to `nn.Linear` and the model construction fails with a `TypeError`. A defensive `int(np.prod(num_outputs))` cast at the top of `CustomModelMNT.__init__` covers the same edge case.
- Multi-agent config registers one policy per agent id (`RCF`, `SCD`, `MNT`) with distinct learning rates and observation/action spaces. `agent_to_policy_map(agent_id)` is the identity for these three.
- Training and eval environments load different instance CSVs via `register_env("RMS_train", ...)` (using `instances/80_train_instance_per_type*`) and `register_env("RMS_eval", ...)` (`instances/20_test_instance_per_type*`); the env is wrapped in `PettingZooEnv`.
- The outer loop (`num_epochs=5000`) linearly decays `entropy_coeff` from 0.01 → 0.001 over the first 70% of epochs. Each epoch calls `algo.train()` until ~12000 episodes have been collected, then runs a manual 4000-episode inference pass and checkpoints to `checkpoints/<prefix-results>` only when the mean total tardiness cost improves. Per-epoch metrics (`average_ep_reward_RCF`, `average_ep_reward_SCD`, `average_ep_reward_MNT`, `average_total_tardiness_cost`) are appended to `results_PPO_<prefix-results>.csv`.
- `CustomMetricCallbacks.on_episode_end` exposes the env's `total_tardiness_cost` to RLlib episode metrics.
- The script silences TF/CUDA noise at top-of-file (env vars set before any heavy import) and adds the repo root to `sys.path` so it works regardless of cwd.

### CLI flags

| Flag | Default | Notes |
|------|---------|-------|
| `--num-env-runners` | 2 | Rollout workers (CPU). |
| `--num-envs-per-env-runner` | 1 | Vectorisation per worker. |
| `--num-cpus-per-env-runner` | 1 | |
| `--num-learners` | 1 | |
| `--num-gpus-per-learner` | 1 | Set to 0 for CPU-only training (also pass `num_gpus=0` to `.resources(...)`). |
| `--num-cpus-per-learner` | 1 | |
| `--train-batch-size` | 512 | Bump to 4096+ on a real GPU. |
| `--gamma` | 0.98 | Discount factor. |
| `--learning-rate-rcf` | 1e-5 | |
| `--learning-rate-scd` | 1e-6 | |
| `--learning-rate-mnt` | 1e-5 | |
| `--rul-init` | 20 | `RUL₀` (try 10 for harsh degradation). |
| `--degradation-prob` | 0.5 | `p` in the Markov chain. |
| `--tau-maint` | 5.0 | Maintenance-duration coefficient `τ`. |
| `--cm-cost` | 1.5 | Corrective coefficient `CM`. |
| `--cbm-cost` | 0.5 | Preventive coefficient `CBM`. |
| `--mnt-threshold-pct` | 0.3 | Fraction of `RUL₀` below which MNT judgment fires. |
| `--fcnet-hiddens` | `100 100 100` | Shared MLP backbone for all three models. |
| `--prefix-results` | `training_results_with_breakdowns_in_all_dataset` | Used in checkpoint dir and CSV filename. |

### Instance CSVs

Each episode is one row from the metadata CSV (`instance_id`, `n`, `m`, `X`, `start`, `end`). `start`/`end` index into the job-list CSV to slice that instance's jobs, which must contain columns `j`, `X`, `arrival time`, `due date`, `unit tardiness penalty`, `tij_M1..tij_MM`. The `final_system_times_*.csv` and the `arrival_rate` / `nb_f` / `nb_e` columns are **no longer used** (Section 4.4 mechanism removed).

### Diagrams

`Diagrams/` contains drawio files documenting the model end-to-end:

- `diagram_1_aec_cycle.drawio` — the three-agent AEC cycle with the MNT and RCF judgment diamonds.
- `diagram_2_timeline.drawio` — annotated Gantt timeline showing how `system_time` advances per event and how the `(last_eval, system_t]` decrement window is audited.
- `diagram_3_per_machine_freeze.drawio` — before / after Gantt of the per-machine freeze with arrows for each of the three case-paths (done / in-progress / not-yet-started).

### Cluster submission

`scripts/train.slurm` is a SLURM script for the Digital Research Alliance of Canada. Edit the three `EDIT-ME` placeholders (account, email, venv path) before the first submission. It loads `python/3.10` + `cuda/12.2` modules, activates the venv, points Ray's scratch at `$SLURM_TMPDIR`, and launches `PPO_training_rllib.py` with sensible defaults (6 env runners × 2 envs each, batch size 4096, 1 GPU). The bottom of the file documents the alternative pattern of rebuilding the venv in `$SLURM_TMPDIR` for clusters where the home filesystem is slow.

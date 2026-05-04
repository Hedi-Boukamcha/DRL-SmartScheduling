# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project overview

Deep Reinforcement Learning framework for scheduling and reconfiguration in a Reconfigurable Manufacturing System (RMS). The goal is to minimize total tardiness cost by training two PPO agents that dynamically decide when/how to switch machine configurations and which job to run next.

## Environment setup and training

- Dependencies: Python + `pandas==2.2.2`, `ray==2.37.0`, `torch==2.5.0`, `pettingzoo`, `tqdm`, `pyarrow`, `scikit-image`, `dm_tree`, `typer` (see `requirement.txt`). A local venv lives in `myenv/`.
- Run PPO training from the repo root so `environment.*` imports resolve:
  ```bash
  python training/PPO_training_rllib.py \
      --num-env-runners 2 --train-batch-size 512 --gamma 0.98 \
      --learning-rate-rcf 1e-5 --learning-rate-scd 1e-6 \
      --fcnet-hiddens 100 100 100 --prefix-results <run_name>
  ```
- `PPO_training_rllib.py` and `PPO_training_rllib_action_mask.py` are twin entry points. The `_action_mask` variant imports `environment.env.RMS_env_with_action_mask` (not present in `environment/env/`) and applies masking in the SCD model's forward as well — only use it if that module has been restored.
- Training expects instance CSVs at paths like `new_instances/3_train_instance_per_type_all_n_m_X_arrival_rate_nb_f_nb_e*.csv` and a `final_system_times_*.csv` file; these are gitignored and must be present at runtime. The `instances/` folder holds alternate CSV splits referenced by evaluation scripts.
- There is no test suite, lint config, or build step in this repo.

## Architecture

### Multi-agent AEC environment (`environment/`)

`environment/env/RMS_env.py` defines `RMSEnv` (PettingZoo `AECEnv`) with two turn-based agents:

- **RCF** (reconfiguration): picks one of 4 strategies to choose the next machine mode. Obs shape `(20,)` + `action_mask(4,)`.
- **SCD** (scheduling): picks one of 8 strategies to select the next job inside the current mode's buffer. Obs shape `(31,)` + `action_mask(8,)`.

The agent-selection loop is non-trivial and lives in `step()`:
1. On `reset`, `agent_selection='RCF'` and `first_step=True`. The first RCF step sets the initial mode with zero reward.
2. After every SCD step, `reconfiguration_judgment(...)` decides whether to flip back to RCF. It returns `True` when the current buffer is empty/overdue-free, when the current mode is under breakdown, or when enough jobs (`njud`) have been processed and the current buffer's tardiness is below the 70th percentile across buffers.
3. After every RCF step, `agent_selection` goes back to SCD.
4. Episode ends when all buffers are empty and no jobs remain to arrive. If buffers empty out but future jobs exist, the env fast-forwards system time and admits the next 10 arrivals.

Environment state is owned by a composition rooted at `RMS` (`environment/components/RMS.py`), which holds `JobBuffers` (one list of `Job`s per mode) and `DeviceLayer` (list of `Machine`s). Jobs are created from the per-instance CSV rows in `reset()` / `step()` based on `arrival time <= system_time`.

### Observations and rewards

- `RMS.get_observation(agent, system_time, current_mode, time_to_breakdown_list)` builds the per-agent feature vector by aggregating min/max/mean/stdev of per-buffer features (`ft1..ft4` for RCF, `ft1..ft8` for SCD). Features are min-max scaled using **hardcoded** global min/max dicts on `RMS` (`global_minimums_RCF/SCD`, `global_maximums_RCF/SCD`); `RMS_env.observe` then clips to `[0, 1]`. Changing the feature set requires updating both the scaling dicts and the Dict observation space shapes declared in `RMSEnv.__init__` and the Ray policy config.
- `compute_scheduling_agent_reward` penalises tardiness in buffer + WIP across the scheduling interval. `compute_reconfiguration_agent_reward` penalises tardiness in buffer/WIP/FNS over the reconfiguration interval and additionally applies a malus for ignoring a buffer whose breakdown is within `DELTA_FOR_BREAKDOWN` and a bonus for selecting such a mode — governed by `alpha_breakdown`, `beta_breakdown`.

### Breakdowns

When `breakdown_on=True`, `panne_par_mode_600(...)` generates non-overlapping breakdown windows per mode (never all modes down at once, ≥100 time units apart for multi-breakdown modes). The tuple format is `(start, end, buffer_index, visited_flag)`. `get_time_to_next_breakdown()` feeds time-to-next-breakdown into the RCF observation, and reconfiguration rewards use the nearest upcoming breakdown to bias the policy.

### End-to-end environment flow

The env follows the PettingZoo AEC contract: at each tick the driver calls `env.last()` → `env.step(action)`, and `agent_selection` advances deterministically. A full episode looks like this:

**1. `reset(seed, options)` — loading one instance**
- Picks the next row from `instances_data` (`executed_instances++`, wraps when exhausted) and reads `n`, `m`, `X`, `arrival_rate`, `nb_f`/`nb_e`, `start`, `end`.
- Looks up `final_system_time` for that `instance_id` from `final_system_time_df`; this value scales breakdown window placement.
- Builds a fresh `RMS(job_buffers=[[] for _ in range(X)], device_layer=[Machine(i, IDLE, 0, 60) for i in range(m)])`.
- Slices the jobs CSV via `[start:end]`, adds an `arrived` column, and admits any job with `arrival time <= 0` into the mode-indexed buffer (`job_buffers[row.X]`).
- Generates breakdown events via `panne_par_mode_600`, keyed by `nb_f` (breakdowns stretched across `final_system_time/2`) or `nb_e` (across the full `final_system_time`).
- Resets `system_time=0`, `current_mode=0`, `jobs_processed_in_current_mode=0`, `first_step=True`, `agent_selection='RCF'`, clears reward dicts.

**2. First RCF tick (`first_step=True`)**
- Action is interpreted as one of the 4 reconfiguration strategies; `buffer_off_index_list` is the set of *empty* buffers (breakdown guard is commented out on the first step intentionally).
- `RMS.generate_reconfiguration(strategy, system_time, off_buffers)` returns the selected mode:
  - `strategy=0`: max total tardiness cost in buffer, among non-blocked buffers.
  - `strategy=1`: max average tardiness cost in buffer.
  - `strategy=2`: max job count in buffer.
  - `strategy=3`: min average safe time (`dueDate - sum(operationTimes) - system_time`).
  If the top-ranked buffer is blocked, a counter `buffer_selected_blocked` is incremented but a non-blocked fallback is still returned.
- All `m` machines have their `currentMode` set to the chosen mode; `current_mode` is updated; `system_time` jumps to `setupTime` (reconfiguration cost). The RCF reward for this step is **hard-coded to 0** (the first decision has no baseline to compare against).
- `first_step=False`; turn passes to SCD.

**3. SCD tick**
- Saves `start_scheduling_time = system_time`.
- `RMS.generate_scheduling(strategy, current_mode, system_time)` picks a job index in `job_buffers[current_mode]`. Strategies (0–7):
  - 0: max current tardiness • 1: max `unitTardinessPenalty` • 2: min safe time • 3: earliest due date • 4: earliest arrival • 5: shortest total processing • 6: longest total processing • 7: highest estimated utilisation rate (via `calcul_estimated_wait_time`).
- `RMS.compute_completion_times(job, system_time)` simulates a flow-shop: machine 0 starts at `system_time`, subsequent machines start at `max(completion_times[i-1], machine[i].available_time)`, each adds the job's `tij_Mi`.
- Tardiness contribution `(unitTardinessPenalty * max(0, C_last - dueDate)) / 1000` is added to `total_tardiness_cost`.
- Every machine's `available_time` is set to the job's completion on that machine; the job's `completion_times` are written back; the job moves from `job_buffers[current_mode]` to `work_in_progress_jobs`; `system_time` advances to the job's completion on machine 0 (pipelining — the next job can start on machine 0 before this one finishes machine m-1).
- SCD reward = `-(1/(end-start)) * (tardiness_BF_current_mode + tardiness_WIP)` over the interval.
- Jobs whose last-machine completion is now ≤ `system_time` are moved from `work_in_progress_jobs` → `finished_jobs` (FNS). Any job from the raw CSV with `arrival time <= system_time` and `arrived==0` is pushed into its mode's buffer.
- `jobs_processed_in_current_mode++`.

**4. `reconfiguration_judgment(...)` after every SCD tick**
Flips `agent_selection` back to `'RCF'` if any of:
- the current mode is inside a live breakdown window,
- the current buffer is empty,
- there are no overdue jobs (`dueDate < system_time`) left in the current buffer,
- `jobs_processed_in_current_mode >= njud` (where `njud = max(nprc, round(n / (X * nrm)))`, i.e. ≥ `max(3, round(n/(3X)))`) **and** the current buffer's mean overdue penalty is below the 70th percentile across buffers.

Otherwise SCD keeps the turn.

**5. Subsequent RCF ticks**
- `system_time = max(job.completion_times[-1] for job in work_in_progress_jobs) + setupTime`, i.e. drain the current WIP before reconfiguring and pay the setup cost again.
- Walks `breakdown_events` and marks any event whose `[start, end]` now covers `system_time` as "visited" (sets its flag to `True`), records the buffer length at `start_time` once in `number_of_jobs_before_breakdown`, and adds that buffer to `buffers_blocked_index_list`. Empty buffers go into `buffers_empty_index_list`. The union is `off_buffers`.
- **Deadlock escape:** if every buffer is in `off_buffers`, find the blocked-but-non-empty buffer whose breakdown ends soonest (`get_closest_active_breakdown_buffer`), remove it from `off_buffers`, and fast-forward `system_time` to that breakdown's `end_time` so reconfiguration can legally target it.
- Choose the new mode via the same `generate_reconfiguration` strategies as in step 2.
- RCF reward (see `compute_reconfiguration_agent_reward`):
  1. Base: `-(1/(end-start)) * (tardiness_BF_all_buffers + tardiness_FNS + tardiness_WIP)`.
  2. Malus `alpha_breakdown * sum(unitTardinessPenalty)` if another buffer's breakdown is within `DELTA_FOR_BREAKDOWN=600` time units and the agent did **not** pick that mode.
  3. Bonus `beta_breakdown * sum(unitTardinessPenalty)` if the agent picked a mode whose breakdown starts within `DELTA_FOR_BREAKDOWN`.
- Drain any remaining WIP to FNS, assert `len(WIP) == 0`, then clear `finished_jobs` (FNS is reset every RCF step — its tardiness has already been counted into the reward). Reconfigure all machines, admit newly arrived jobs, hand turn back to SCD.

**6. Per-step termination and time advancement**
- After each step, if every buffer is empty:
  - If some CSV jobs still have `arrived==0`: sort by `arrival time`, take the next 10, admit them, set `system_time = max(arrival time)` of those 10, force `agent_selection='RCF'` and print `"avancer le temps pour les jobs non arrivés"`. This prevents stalls when there is an arrival gap.
  - Otherwise: set `terminations[agent]=True` for both agents, fast-forward `system_time` to the last WIP completion, flush WIP → FNS, and (if breakdowns are on) save a per-instance breakdown plot under `breakdowns_events_in_first_half_time_4_events_per_mode/break_down_events_<executed_instances>.png`. Episode ends.
- `_accumulate_rewards()` is called at the end of every `step` so `env.last()` returns the correct cumulative reward for the next agent.

**7. Observation construction (`observe(agent)`)**
- Calls `RMS.get_observation(agent, system_time, current_mode, time_to_breakdown_list)`, clips to `[0, 1]`, and pairs it with `get_action_mask(agent)` (currently all ones — masks are built but don't restrict anything yet).
- RCF obs: per-buffer `ft1..ft4` (length, sum of overdue penalties, mean overdue penalty, mean safe time), min-max scaled using `global_minimums_RCF`/`global_maximums_RCF`, then aggregated as `(max, min, mean, stdev)` across buffers → 16 values. Plus `(max, min, mean, stdev)` over scaled `time_to_breakdown_list` → 4 values. Total: 20.
- SCD obs: if the current buffer is empty, the full 31-dim vector is zeros (short-circuit). Otherwise `ft1` (buffer length, scalar) + per-job `ft2..ft8` (overdue penalty, unit penalty, safe time, due date, arrival, total operation time, estimated utilisation rate) aggregated as `(max, min, mean, stdev)` → 28 values, plus scaled counts of zero/non-zero entries in `ft2` → 2. Total: 31. Raw per-step features are also appended to `rms.rcf_features_df`/`scd_features_df` for offline analysis (see `RMS.save_features`).

### Agent interaction loop (driver side)

Training and inference both iterate like this:

```python
env.reset(seed=...)
for agent in env.agent_iter():                    # yields 'RCF' or 'SCD' per tick
    obs, reward, termination, truncation, info = env.last()
    if termination or truncation:
        action = None
    else:
        policy = algo.get_policy(agent_to_policy_map(agent))  # 'RCF' or 'SCD'
        action, _, _ = policy.compute_single_action(
            {"observation": obs["observation"], "action_mask": obs["action_mask"]},
            explore=False,   # True during rollout sampling
        )
    env.step(action)
# Episode-level metrics: env.total_tardiness_cost, env.list_of_RCF_rewards, env.list_of_SCD_rewards
```

RLlib's `PettingZooEnv` wraps this loop internally during training; the explicit inference loop at the bottom of `PPO_training_rllib.py` uses it directly for per-epoch evaluation.

### Training (`training/`)

`PPO_training_rllib.py` wires the env to Ray RLlib 2.37 **old API stack** (`api_stack(enable_rl_module_and_learner=False, enable_env_runner_and_connector_v2=False)`). Key points:

- Two custom `TorchModelV2` classes (`CustomModelRCF`, `CustomModelSCD`) do a 4-layer MLP. RCF adds `-1e9 * (1 - action_mask)` to logits; SCD builds the mask but does **not** apply it in `PPO_training_rllib.py` (see line `masked_logits = logits` in `CustomModelSCD.forward`). If SCD masking matters, use the `_action_mask` variant once the corresponding env module is restored.
- Multi-agent config registers one policy per agent id (`RCF`, `SCD`) with distinct learning rates, and maps agent→policy by id.
- Training and eval environments load different instance CSVs via `register_env("RMS_train", ...)` and `register_env("RMS_eval", ...)`; the env is wrapped in `PettingZooEnv`.
- The outer loop (`num_epochs=5000`) linearly decays `entropy_coeff` from 0.01 → 0.001 over the first 70% of epochs. Each epoch calls `algo.train()` until ~12000 episodes have been collected, then runs a manual 4000-episode inference pass using `policy.compute_single_action(..., explore=False)` and checkpoints to `checkpoints/<prefix-results>` only when the mean total tardiness cost improves. Per-epoch metrics are appended to `results_PPO_<prefix-results>.csv`.
- `CustomMetricCallbacks.on_episode_end` exposes the env's `total_tardiness_cost` to RLlib episode metrics.

### Instance CSVs

Each episode is one row from the metadata CSV (`instance_id`, `n`, `m`, `X`, `arrival_rate`, `nb_f` or `nb_e`, `start`, `end`). `start`/`end` index into the job-list CSV to slice that instance's jobs, which must contain columns `j`, `X`, `arrival time`, `due date`, `unit tardiness penalty`, `tij_M1..tij_MM`. The `final_system_times_*.csv` provides a per-instance `final_system_time` used to scale breakdown windows.

# Complete Project Audit and Operator Guide

## Executive summary

This repository is an implemented, deterministic, rule-based decentralized
multi-agent research system—not merely the random-action baseline still
available in `main.py --legacy`. Its main research question is:

> When should agents communicate to achieve reliable coordination without
> unnecessary communication?

The current system runs three agents and three landmarks in MPE2
`simple_spread_v4`. Each agent observes locally, maintains a private belief,
chooses a discrete action using cooperative rules, estimates uncertainty, and
may exchange typed messages through one of four communication strategies. The
project includes episode/data generation, dataset validation, a matched-seed
experiment, statistical comparisons, charts, and an automated test suite.

The existing dataset is substantial and internally consistent under the
checks performed for this audit: 5,200 episodes, 525,663 observations,
525,663 decisions, and 247,237 communication events. However, the full
dataset's observation-mode schedule is perfectly aliased with its scenario
schedule. Cross-mode and cross-scenario comparisons therefore cannot identify
the independent effect of either factor. The matched experiment is restricted
to `standard_uniform` and its test seeds overlap 50 seeds in the full dataset.
Those are design/independence caveats, not software integrity failures.

This guide documents the implementation as it exists, the measured data, the
dashboard behavior, and the limitations that should constrain interpretation.
It supersedes the older baseline-only description in
[`audit_and_architecture.md`](./audit_and_architecture.md).

## 1. Repository and execution map

| Area | Responsibility |
|---|---|
| `main.py` | Preserves a legacy random-action MPE2 loop (`--legacy`) and provides the current rule-based episode CLI. |
| `config/environment.yaml` | Three-agent/three-landmark environment, four observation modes, four initial scenarios. |
| `config/communication.yaml` | Strategies, channel delivery/cost settings, selective-policy thresholds and cooldowns. |
| `config/experiment.yaml` | Pilot/full dataset schedules, seed partitions, and matched-experiment settings. |
| `environment/mpe_environment.py` | Loads environment settings and creates MPE2 `simple_spread_v4`. |
| `environment/environment_wrapper.py` | Applies initial scenarios and exposes ground-truth metrics to the evaluator, not agents. |
| `agents/base_agent.py` | Observation parsing, private `WorldBelief`, agent interfaces, message reception and stale-belief pruning. |
| `agents/decision_module.py` | Cooperative target selection, action utility calculation, collision avoidance and softmax action probabilities. |
| `agents/uncertainty_estimator.py` | Entropy, decision margin, epistemic uncertainty, coordination uncertainty, aggregate uncertainty and confidence. |
| `agents/rule_based_agent.py` | Perception → belief fusion → action and uncertainty → no-message counterfactual. |
| `communication/message.py` | `SHARE`, `REQUEST`, `ALERT` records and deterministic payload byte/cost calculation. |
| `communication/communication_policies.py` | `no_comm`, `continuous`, `periodic`, and `selective` policies. |
| `communication/communication_manager.py` | Evaluates communication decisions, limits sends, applies delivery probability, routes messages and logs silence/sends. |
| `evaluation/metrics.py` | Episode execution, step/episode records, outcome metrics and optional visualization-only frame capture. |
| `dataset/generate_dataset.py` | Reproducible pilot/full schedules and multi-format dataset generation. |
| `dataset/validate_dataset.py` | Schema, row-count, value-bound and referential/physics-consistency checks. |
| `experiments/run_experiments.py` | Matched-seed experiment over four strategies and three observation modes. |
| `experiments/statistical_analysis.py` | t-based confidence intervals and paired t/Wilcoxon comparisons. |
| `evaluation/visualizations.py` | Static research comparison and trade-off charts. |
| `visualization/dashboard.py` | Local HTTP API for actual dataset records and existing live simulation runner. |
| `visualization/dashboard.html` | Interactive browser interface; no separate frontend project. |
| `tests/` | Unit and integration tests. |
| `data/processed/full_dataset/` | Existing generated project dataset (binary outputs are excluded from Git). |
| `results/` | Existing matched experiment outcomes, summaries, comparisons and figures. |

### Main runtime facts

- Environment: MPE2 `simple_spread_v4`, PettingZoo parallel API.
- Agents/landmarks: 3/3.
- Per-agent observation: 18 values; discrete action space of 5.
- Episode cap: 100 cycles; task success occurs when all landmarks are covered.
- Actions: index `0` no-op, `1` left, `2` right, `3` down, `4` up.
- Agent policy: transparent, deterministic cooperative rules; no trained RL
  policy is currently used.
- The legacy CLI still runs a separate random-action baseline. The normal CLI
  uses the rule-based runner.

## 2. End-to-end system behavior

At each timestep, the existing runner follows this sequence:

1. Deliver messages received from the preceding communication step into each
   agent's private belief.
2. Prune expired peer beliefs and old requests/alerts.
3. Parse the agent's own 18-dimensional MPE2 observation. Optional Gaussian
   sensor noise is applied only to external-entity slots; local observations
   update that agent's landmark and peer beliefs.
4. Compute an action and intended target from locally sensed and communicated
   information. A second counterfactual decision is computed with communicated
   landmark/peer claims disabled.
5. Estimate uncertainty and confidence from the action distribution,
   missing/noisy/stale information, target contention and nearby peers.
6. Evaluate the selected communication strategy. The communication manager
   records both decisions to send and decisions to remain silent, then logs
   and attempts eligible messages.
7. Step the MPE2 environment with the chosen actions.
8. The external evaluator reads ground truth for positions, collisions,
   coverage, reward and episode outcomes. Ground-truth metrics are not exposed
   to an agent's decision process.

Messages sent at step `t` are delivered to inboxes and processed by agents on a
subsequent agent step. A communication decision is not itself a transmission:
the `comm_decision_sent` field indicates the policy decision, while
`communication_events` contains the resulting sender-to-receiver records.

### Agent policy and uncertainty

The decision module chooses the nearest unclaimed known landmark, using
communicated peer target claims to yield conflicts deterministically. It
constructs an attractive force toward the target and a repulsive force for
nearby peers, then scores the five discrete actions and applies softmax. When
no landmark is known, it explores toward the workspace center or uses a
deterministic agent-specific patrol direction. Current default decision
parameters include `kp=2.8`, `kd=0.85`, collision-avoidance radius `0.45`,
repulsion gain `0.45`, and softmax temperature `4.0`.

For normalized action probabilities `p`, the measured policy uncertainty is:

- Normalized entropy: `H(p) / log(5)`.
- Margin uncertainty: `1 - (p_top1 - p_top2)`.
- Epistemic uncertainty:
  `clip(0.55 * missing_landmark_fraction + 0.30 * clip(noise_std / 0.25, 0, 1) + 0.15 * mean_staleness, 0, 1)`.
- Coordination uncertainty is the maximum of a `0.65` target-conflict
  component and a collision-proximity component up to `0.75`, clipped to
  `[0, 1]`.
- Aggregate uncertainty:
  `clip(0.30 * normalized_entropy + 0.15 * margin_uncertainty + 0.30 * epistemic + 0.25 * coordination, 0, 1)`.
- Decision confidence:
  `clip(p_top1 * (1 - 0.55 * epistemic - 0.35 * coordination), 0, 1)`.

These are deterministic heuristics from the code, not learned or empirically
calibrated probabilities of correctness. A high confidence score should not be
interpreted as a statistically calibrated likelihood.

### Observation and initial-scenario modes

| Mode | Actual configured regime |
|---|---|
| `full_clean` | Full observability, no added local sensor noise. |
| `partial_radius` | Limited sensing radius 1.1 with masked observation slots; no added noise. |
| `noisy_obs` | Full observability with local Gaussian noise, standard deviation 0.12. |
| `partial_and_noisy` | Limited radius 1.25 plus local Gaussian noise, standard deviation 0.08. |

The environment wrapper supports `standard_uniform`, `clustered_agents`,
`clustered_landmarks`, and `symmetric_conflict` initial arrangements. These
change initialization, not the underlying MPE2 physics/reward function.

## 3. Communication protocol and triggers

The configured channel allows up to two messages per sender per step, has
delivery probability `1.0`, base cost `0.05`, and byte cost `0.0005` per
serialized UTF-8 payload byte. Message IDs are deterministic within each
episode. With delivery probability 1.0, the existing full dataset contains no
channel-delivery failures; that does not demonstrate robustness under lossy
communication.

| Strategy | Implemented behavior |
|---|---|
| `no_comm` | Never sends. Silence decisions remain logged. |
| `continuous` | Sends `SHARE` to each other agent at every active step, subject to the configured per-step message cap. |
| `periodic` | Sends `SHARE` to each peer when `timestep % periodic_interval == 0`; default interval is 5. |
| `selective` | Sends targeted or broadcast `SHARE`, `REQUEST`, and/or `ALERT` messages according to current beliefs, uncertainty, conflict, collision risk, information changes, cooldown and deduplication rules. |

The selective policy's configured thresholds are uncertainty `0.52`,
confidence `0.42`, collision risk distance `0.45`, conflict distance margin
`0.25`, observation-change magnitude `0.35`, minimum known landmarks `3`,
cooldown `4` steps, and target-change sharing enabled. The implementation also
uses type-specific cooldowns for some triggers, and replies to pending requests.
For example:

- A nearby collision-risk peer or a peer with a conflicting target can receive
  a targeted `ALERT`.
- A missing-landmark belief can trigger a `REQUEST` to the nearest visible
  peer, or all peers if none is visible.
- An agent can send `SHARE` for a changed target, newly discovered landmark,
  high uncertainty/low confidence, or a sufficiently changed observation when
  a peer belief is stale.
- Silence is a valid outcome and is logged with the policy's reason.

`SHARE` serializes sender position/velocity, target assignment and known
landmark information. `REQUEST` asks for missing landmark/target information.
`ALERT` identifies a collision or target-conflict concern. Content shown in
the dashboard comes from the actual message payload.

### Message-influence interpretation

The agent compares the message-aware decision with the decision that ignores
communicated beliefs. If the selected action or target differs, the runner
marks the delivered messages received in that batch as influential. Thus a
per-message `influenced_decision` flag is **batch-associated attribution**;
when several messages arrive together it is not isolated per-message causal
attribution. Do not treat `message_influence_rate` as proof that each marked
message independently caused the changed action.

## 4. Dataset schema and relationships

The inspected Parquet schemas use Arrow `large_string`, `int64`, `double`, and
`bool` columns. JSON-encoded values are stored as strings in Parquet/CSV and
decoded for display by the dashboard record explorer.

### `episodes.parquet` — 5,200 rows, 15 columns

| Field | Arrow type | Meaning |
|---|---|---|
| `episode_id` | large_string | Unique episode key. |
| `random_seed` | int64 | Reproducibility seed. |
| `environment_name` | large_string | MPE2 environment name. |
| `number_of_agents` | int64 | Agent count. |
| `number_of_landmarks` | int64 | Landmark count. |
| `maximum_cycles` | int64 | Episode cycle cap. |
| `episode_length` | int64 | Actual executed steps. |
| `terminated`, `truncated` | bool | Environment termination/time-limit flags. |
| `observation_mode`, `scenario_type` | large_string | Configured sensing and initialization. |
| `communication_strategy` | large_string | Configured strategy. |
| `agent_policy` | large_string | Agent policy identifier. |
| `split` | large_string | `calibration`, `validation`, or `test`. |
| `experimental_configuration` | large_string | JSON configuration snapshot. |

### `agent_observations.parquet` — 525,663 rows, 15 columns

| Field(s) | Arrow type | Meaning |
|---|---|---|
| `episode_id`, `agent_id`, `observation_vector`, `local_env_summary` | large_string | Episode/agent keys, JSON raw local observation, JSON visibility/delta summary. |
| `timestep`, `visible_landmarks_count`, `visible_agents_count`, `known_landmarks_belief_count` | int64 | Step index and local perception/belief counts. |
| `obs_vel_x`, `obs_vel_y`, `obs_pos_x`, `obs_pos_y`, `nearest_landmark_dist_obs`, `nearest_agent_dist_obs`, `observation_noise_std` | double | Agent-local sensed state, distances, and configured noise. |

### `agent_decisions.parquet` — 525,663 rows, 25 columns

| Field(s) | Arrow type | Meaning |
|---|---|---|
| `episode_id`, `agent_id`, `action_probabilities`, `decision_reason`, `decision_features`, `comm_decision_reason` | large_string | Keys, JSON probability/features, and decision/communication explanation. |
| `timestep`, `selected_action`, `previous_action`, `step_collisions_agent`, `step_conflicts_team` | int64 | Step, action indices, and evaluator-only count fields. |
| `decision_confidence`, `uncertainty_score`, `action_entropy`, `epistemic_uncertainty`, `coordination_uncertainty`, `agent_pos_x_true`, `agent_pos_y_true`, `nearest_landmark_dist_true`, `assigned_landmark_dist_true`, `landmark_coverage_ratio`, `env_reward` | double | Probability/uncertainty, evaluator-only state/metrics, coverage and reward. |
| `comm_decision_sent`, `influenced_by_messages`, `task_completed_step` | bool | Communication decision and message-counterfactual/outcome flags. |

The primary logical key is `(episode_id, timestep, agent_id)`.

### `communication_events.parquet` — 247,237 rows, 13 columns

| Field(s) | Arrow type | Meaning |
|---|---|---|
| `message_id`, `episode_id`, `sender_agent`, `receiver_agent`, `message_type`, `communication_trigger`, `message_content` | large_string | IDs, endpoints, protocol, trigger and JSON payload. |
| `timestep`, `payload_bytes` | int64 | Transmission step and serialized payload byte length. |
| `uncertainty_at_transmission`, `message_cost` | double | Sender uncertainty and calculated communication cost. |
| `delivered`, `influenced_decision` | bool | Delivery and batch-associated counterfactual flags. |

`message_id` is unique in the audited dataset; each event references an
existing episode.

### `episode_outcomes.parquet` — 5,200 rows, 23 columns

| Field(s) | Arrow type | Meaning |
|---|---|---|
| `episode_id`, `communication_strategy`, `observation_mode`, `scenario_type`, `split` | large_string | Episode key and experiment conditions. |
| `random_seed`, `completion_time`, `total_collisions`, `total_conflicts`, `total_messages_attempted`, `total_messages_delivered`, `messages_share`, `messages_request`, `messages_alert` | int64 | Seed and episode count/time measures. |
| `total_episode_reward`, `average_agent_reward`, `final_landmark_coverage`, `collision_frequency`, `conflict_frequency`, `total_communication_cost`, `message_influence_rate`, `coordination_efficiency` | double | Episode-level continuous metrics. |
| `task_success` | bool | Whether all landmarks were covered. |

Episode-level tables join on `episode_id`; per-agent observation and decision
tables join on `(episode_id, timestep, agent_id)`; message events join by
`episode_id` and have their own `message_id`.

## 5. Existing data audit and experiment results

### Integrity checks observed

Read-only inspection of the existing Parquet outputs found:

- Episodes/outcomes: 5,200 rows each.
- Observation/decision rows: 525,663 each; per-agent step keys are unique and
  every observed row has exactly one corresponding decision.
- Communication events: 247,237; unique `message_id`s, no orphan episode
  references, no duplicate complete rows.
- No nulls in the five Parquet tables and no duplicate complete rows.
- Every episode has one outcome; episode-level and per-step record joins
  matched. No orphan messages were found.
- All recorded messages were delivered (`delivery_probability: 1.0`).
- The full data has 4,564 successful and 636 unsuccessful episodes.
- Seed-level splits are disjoint: calibration seeds 1000–1064 (65 seeds,
  1,040 episodes), validation 2000–2064 (65, 1,040), and test 3000–3194
  (195, 3,120). Each seed covers four observation modes × four strategies.

The validator checks required outputs, episode uniqueness and correspondence,
missing values in core tables, observation vector shape/finiteness, expected
step-row counts, sequential decision timesteps, probability/uncertainty/action
bounds, and message IDs/references/types/cost. The independent audit above
also checked composite-key uniqueness. The validator itself does not
explicitly reject every possible duplicated composite observation/decision
key, so a future validator improvement is warranted.

### Important design confound

The generator increments the scenario index once per observation mode in a
seed block, then emits all four strategies for that mode/scenario pair. The
resulting 5,200-row dataset contains only these cells:

| Observation mode | Associated scenario | Episodes |
|---|---|---:|
| `full_clean` | `standard_uniform` | 1,300 |
| `partial_radius` | `clustered_agents` | 1,300 |
| `noisy_obs` | `clustered_landmarks` | 1,300 |
| `partial_and_noisy` | `symmetric_conflict` | 1,300 |

Each mode is thus perfectly aliased with one scenario. The within-cell strategy
comparison is matched across strategies for the same seed and scenario.
Comparing a mode to another mode also changes scenario, so those differences
cannot be attributed to observation regime alone. Similarly, the scenario
breakdown does not isolate a scenario effect. Preserve the existing dataset;
for a future release, use a fully crossed mode × scenario schedule with
independently assigned, matched seeds and document the new experiment
separately.

### Full-dataset descriptive averages

The following are means over all 5,200 generated episodes (all splits and all
four mode/scenario pairs); they describe this dataset and are not estimates
that isolate scenario or observation effects.

| Strategy | Success rate | Reward | Collisions/step | Messages/episode | Cost/episode | Efficiency |
|---|---:|---:|---:|---:|---:|---:|
| `no_comm` | 55.23% | -129.1166 | 0.1837 | 0.0000 | 0.0000 | 0.6861 |
| `continuous` | 98.46% | -32.9228 | 0.0539 | 130.4169 | 29.9247 | 0.8474 |
| `periodic` | 98.77% | -34.8851 | 0.0616 | 29.8846 | 6.8320 | 0.8963 |
| `selective` | 98.62% | -34.0604 | 0.0586 | 29.8808 | 5.2077 | 0.9071 |

### Test split descriptive success/message/cost means

Each displayed mode has 195 episodes per strategy, but the scenarios are
fixed by the confounded schedule described above. Cells below show
`success rate / messages per episode / cost per episode`.

| Mode (scenario) | `no_comm` | `continuous` | `periodic` | `selective` |
|---|---|---|---|---|
| `full_clean` (`standard_uniform`) | 55.4% / 0 / 0 | 99.0% / 117.9 / 27.28 | 99.0% / 28.2 / 6.51 | 99.5% / 19.7 / 3.47 |
| `partial_radius` (`clustered_agents`) | 44.1% / 0 / 0 | 95.4% / 133.2 / 29.62 | 96.4% / 31.1 / 6.88 | 95.9% / 44.0 / 6.95 |
| `noisy_obs` (`clustered_landmarks`) | 93.8% / 0 / 0 | 100% / 149.8 / 34.92 | 100% / 33.8 / 7.86 | 100% / 32.7 / 5.78 |
| `partial_and_noisy` (`symmetric_conflict`) | 23.1% / 0 / 0 | 100% / 120.8 / 28.03 | 100% / 27.3 / 6.28 | 100% / 22.3 / 4.41 |

The outcome table includes reward, collision rate, delivered/attempted
messages, costs, conflicts and efficiency as well; use dashboard filters or
the underlying outcome Parquet for those values.

### Matched-seed experiment and its limitations

`results/matched_experiment_outcomes.parquet` contains 600 runs: 50 seeds
(3000–3049) × three modes (`full_clean`, `partial_radius`, `noisy_obs`) × four
strategies, all using `standard_uniform` and test split. This supports
same-seed strategy comparisons under those conditions, but it does not test
all four scenarios or `partial_and_noisy`.

Its seeds overlap the full-dataset test split. In particular, all 50
`full_clean`/`standard_uniform` seeds and four strategies occur in both
products: 200 parameter/seed conditions were verified to have exactly equal
success, reward, message-count and communication-cost outcomes. Therefore the
matched outputs must not be described as independent replications of those
full-dataset rows.

The checked-in paired analysis compares `selective` with `no_comm`,
`continuous`, and `periodic` by common seed, using paired t-tests and Wilcoxon
tests across multiple metrics. For the `full_clean` selective-vs-continuous
message-influence comparison, the existing summary reports means 0.264597
versus 0.199741 over 50 pairs (paired t-test `p=0.000067`, Wilcoxon
`p=0.000092`). The tests are not adjusted for multiple comparisons. The
influence measure is batch-associated (see above), not individual-message
causality.

## 6. Dashboard operator guide

### Start it

From `C:\Decentralized_AI_Research` in PowerShell:

```powershell
.\venv\Scripts\python.exe -m visualization.dashboard
```

Open `http://127.0.0.1:8765`. The server binds to loopback by default. Stop it
with Ctrl+C.

### Controls and evidence sources

- **Comparison source / filters / metric:** computed from existing outcome
  rows in the full dataset or existing matched-test Parquet output. Each
  chart shows filtered sample counts and a direction/interpretation note.
- **Load saved trace:** reconstructs a historical episode from episode,
  observation, decision and communication records. Historical belief positions
  were not saved, so the UI exposes only recorded known-landmark counts and
  explicitly marks detailed belief data as unavailable. Historical paths use
  recorded post-step positions; they are not a persisted frame-by-frame
  rendering.
- **Live episode:** calls the existing `run_simulation_episode` function and
  retains optional frames only for visualization. It is a synchronous
  full-episode request; it cannot be paused mid-simulation. Playback controls
  apply to the stored completed trace.
- **Replay controls:** previous/next, start/pause/resume, reset, speed
  selection, direct slider seeking, and message-count bar selection.
- **Step-by-step decision trace:** recorded local perception, belief,
  uncertainty components, selected action/rationale, communication choice,
  transmitted messages and final outcome. It distinguishes live snapshots
  from historical fields that are unavailable.
- **Communication network:** draws only messages in the current timestep,
  shows sender, receiver, protocol, trigger, actual payload, delivery and cost.
  The timeline counts transmissions, not communication decisions.
- **Same-seed live strategy comparison:** runs the existing simulation once
  for each configured strategy with identical seed, scenario and observation
  mode. It is a useful demonstration, not statistical inference; it does not
  write or alter existing data.
- **Dataset record explorer:** exposes schema, Arrow types, field
  descriptions, actual rows, exact filters and 25-record pagination. The
  server scans Parquet in bounded batches; filters on mode/scenario/strategy
  are joined through episode IDs for per-step/message tables that do not store
  those experiment labels directly.
- **Uncertainty rules:** shows configured selective thresholds and the
  observed per-agent communication decision reason. It does not infer a
  counterfactual event or fabricate a message.

The dashboard uses standard-library `http.server`, the project's existing
PyArrow/YAML/Pandas/runtime dependencies, and a single HTML/CSS/JavaScript
file. No new standalone app, duplicate simulator, framework, or dependency is
introduced.

### API overview

- `GET /` — dashboard HTML.
- `GET /api/analytics` — dataset counts and filtered outcome aggregates.
- `GET /api/episode?episode_id=...` — historical episode trace.
- `GET /api/records?...` — schema and a bounded filtered Parquet page.
- `POST /api/simulate` — one existing live episode.
- `POST /api/compare` — four same-condition existing live episodes.

The API is intended for local use, not deployment as a public service. The
simulation endpoints are synchronous and can take time for long episodes.

## 7. Reproduction and verification commands

Run commands from the repository root with the project's `venv`:

```powershell
# Existing CLI, deterministic rule-based simulation
.\venv\Scripts\python.exe main.py --strategy selective --observation-mode partial_radius --seed 42

# Preserve and run original random-action baseline
.\venv\Scripts\python.exe main.py --legacy

# Existing full suite
.\venv\Scripts\python.exe -m pytest tests/ -v

# Validate the existing generated dataset
.\venv\Scripts\python.exe -m dataset.validate_dataset data\processed\full_dataset

# Regenerate the full dataset only when intentionally requested
.\venv\Scripts\python.exe -m dataset.generate_dataset --mode full --workers 8

# Run matched-seed experiment (writes under results by default)
.\venv\Scripts\python.exe -m experiments.run_experiments
```

The generation/experiment commands write output; use an explicitly chosen
temporary directory inside this repository when doing a non-destructive
verification run.

## 8. Audit findings and recommended next research steps

### Methodological / scientific limitations

1. **Crossed design:** generate a new, fully crossed observation-mode ×
   scenario design with matched seeds. Keep it as a new named dataset and do
   not overwrite the current dataset or reinterpret existing rows.
2. **Seed overlap:** reserve non-overlapping seeds for the matched experiment
   or explicitly treat it as a resampling/analysis of a subset, not an
   independent result.
3. **Influence attribution:** preserve batch-level flags but add a separate,
   clearly named batch attribution field, or design a per-message ablation/
   counterfactual protocol before making causal claims.
4. **Multiple testing:** report the unadjusted nature of existing p-values;
   define primary metrics and an appropriate multiplicity strategy for new
   confirmatory work.
5. **Communication failure:** vary delivery probability in a controlled
   experiment; current generated messages are all delivered.
6. **Statistical power and generalization:** use multiple seeds and scenarios
   in the crossed design; present confidence intervals and avoid treating a
   one-seed dashboard sweep as evidence of general performance.
7. **Metric interpretation:** coordination efficiency is a weighted composite
   of coverage, speed, safety and communication parsimony. It is not
   independent of those components and should not replace reporting them.

### Engineering and documentation

- Extend `dataset/validate_dataset.py` to check uniqueness of the observation
  and decision composite keys, message episode/ID relationships across both
  JSONL and Parquet outputs, and exact one-to-one observation/decision joins.
- Keep the dashboard's distinction between persisted historical values and
  live-only belief details; do not reconstruct unavailable historical beliefs
  as though they were recorded.
- The old `docs/audit_and_architecture.md` and portions of earlier project
  descriptions characterize implemented modules as missing. Use this report
  as the current implementation guide, then revise/archive earlier
  phase-specific notes when their history is no longer useful.
- Existing tests cover the original system and focused dashboard behavior.
  Add broader end-to-end coverage when new APIs or data formats change.

## 9. Scope and remaining work

The dashboard is a local interactive visualization, not a distributed
multi-user monitoring service. It replays stored records and can launch
single episodes or four-run demonstrations through the existing runner. It
does not implement real-time streaming, mid-episode intervention, MARL
training, isolated per-message causal attribution, a fully crossed replacement
dataset, delivery-failure experiments, or multiplicity-corrected statistical
inference. Those are research/engineering extensions, not capabilities to
imply from the current interface.

## 10. Verification performed for this update

- Full suite: **16 passed** (`python -m pytest tests -q`).
- Original rule-based CLI: `main.py --strategy selective
  --observation-mode partial_radius --seed 42` completed successfully; the
  episode succeeded in 17 steps with 18 attempted messages.
- Existing full dataset validator: valid; 5,200 episodes, 525,663
  observations/decisions, 247,237 communication events, 4,564 successes,
  636 failures, and no reported validation errors.
- Temporary pilot generation inside the existing workspace: 4 episodes,
  132 observations, 132 decisions and 90 messages; the generated output passed
  the dataset validator. The temporary directory and generator-written
  metadata side effect were restored/removed after the check.
- Temporary matched-experiment run: 12 episodes (one seed × three configured
  observation modes × four strategies); produced outcome, summary, statistical
  and chart outputs successfully. Temporary outputs were removed afterward.
- Dashboard browser verification: analytics loaded; historical replay showed
  agent panels and step events; reset/next controls worked; record exploration
  loaded rows and schema, followed linked communication filters, and returned
  an empty page for a non-existent mode/scenario pair; the four-strategy
  same-seed simulation sweep and a selectable live episode both completed.
  The local dashboard server was stopped after verification.
- Dashboard JavaScript parsed successfully with Node.js. Focused dashboard
  tests also passed (`4 passed`).
- The project `venv` is the tested runtime. The editor/Pylance-selected
  interpreter in this workspace did not resolve `pyarrow` and `yaml`, while
  the repository `venv` imported them and passed the test/CLI/dashboard checks;
  select `.\venv\Scripts\python.exe` as the workspace interpreter to align
  editor analysis with the working runtime.

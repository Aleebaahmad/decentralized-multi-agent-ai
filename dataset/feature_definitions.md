# Dataset Feature Definitions and Metric Formulas

This document defines every table, feature, data type, and derived metric in the simulation-generated MPE2 Simple Spread dataset.

## Dataset Files

Each dataset release stores five separated tables:

1. `episodes.parquet` / `episodes.csv` — Episode-level metadata and configuration.
2. `agent_observations.parquet` / `agent_observations.csv` — Per-agent, per-timestep observations and derived local features.
3. `agent_decisions.parquet` / `agent_decisions.csv` — Per-agent, per-timestep actions, probabilities, uncertainty estimates, communication choices, and step-level coordination indicators.
4. `communication_events.jsonl` (and `.parquet` / `.csv`) — Attempted and delivered inter-agent messages (`SHARE`, `REQUEST`, `ALERT`).
5. `episode_outcomes.parquet` / `episode_outcomes.csv` — Aggregated episode-level performance, communication overhead, and efficiency metrics.

---

## 1. `episodes`

| Column | Type | Description |
|---|---|---|
| `episode_id` | string | Unique episode identifier (`ep_00001`, ...). |
| `random_seed` | int | Deterministic seed passed to MPE2 `reset(seed)` and agent/channel RNGs. |
| `environment_name` | string | MPE2 scenario identifier (`simple_spread_v4`). |
| `number_of_agents` | int | Number of agents (`3`). |
| `number_of_landmarks` | int | Number of landmarks (`3`). |
| `maximum_cycles` | int | Maximum simulation steps per episode (`100`). |
| `episode_length` | int | Actual executed timesteps (`1..maximum_cycles`). |
| `terminated` | bool | True when all landmarks are covered within `CAPTURE_RADIUS = 0.1`. |
| `truncated` | bool | True when episode reached `maximum_cycles` without terminating early. |
| `observation_mode` | string | Sensing condition (`full_clean`, `partial_radius`, `noisy_obs`, `partial_and_noisy`). |
| `scenario_type` | string | Initial spatial configuration (`standard_uniform`, `clustered_agents`, `clustered_landmarks`, `symmetric_conflict`). |
| `communication_strategy` | string | Policy under test (`no_comm`, `continuous`, `periodic`, `selective`). |
| `agent_policy` | string | Agent decision architecture (`rule_based_cooperative`). |
| `split` | string | Seed-level partition (`pilot`, `calibration`, `validation`, `test`). |
| `experimental_configuration` | JSON string | Full serialized configuration dictionary for exact reproducibility. |

---

## 2. `agent_observations`

| Column | Type | Description |
|---|---|---|
| `episode_id` | string | Foreign key to `episodes.episode_id`. |
| `timestep` | int | Zero-indexed simulation cycle (`0..episode_length-1`). |
| `agent_id` | string | Agent identifier (`agent_0`, `agent_1`, `agent_2`). |
| `observation_vector` | JSON array[18] | Raw unmodified MPE2 `simple_spread_v4` float32 observation vector: `[vel(2), pos(2), rel_landmarks(6), rel_others(4), mpe_comm(4)]`. |
| `obs_vel_x`, `obs_vel_y` | float | Agent velocity components parsed from `observation_vector[0:2]`. |
| `obs_pos_x`, `obs_pos_y` | float | Agent position components parsed from `observation_vector[2:4]`. |
| `visible_landmarks_count` | int | Number of landmarks within sensing range (not masked to `[0, 0]`). |
| `visible_agents_count` | int | Number of other agents within sensing range. |
| `nearest_landmark_dist_obs` | float | Euclidean distance to nearest locally observed landmark (`-1.0` if none visible). |
| `nearest_agent_dist_obs` | float | Euclidean distance to nearest locally observed peer (`-1.0` if none visible). |
| `observation_noise_std` | float | Standard deviation of local sensor Gaussian noise applied in `ObservationProcessor`. |
| `known_landmarks_belief_count` | int | Total landmarks known in the agent's local `WorldBelief` (sensing + delivered messages). |
| `local_env_summary` | JSON object | Observation delta magnitude and indices/IDs of locally visible landmarks and peers. |

---

## 3. `agent_decisions`

| Column | Type | Description |
|---|---|---|
| `episode_id`, `timestep`, `agent_id` | string/int | Composite primary key (`episode_id, timestep, agent_id`). |
| `selected_action` | int | Chosen action in `Discrete(5)`: `0=noop, 1=left, 2=right, 3=down, 4=up`. |
| `previous_action` | int | Action chosen at `t - 1` (`-1` at `t = 0`). |
| `action_probabilities` | JSON array[5] | Softmax probability distribution over actions $p(a) = \text{softmax}(\tau U(a))$, summing to $1.0$. |
| `action_entropy` | float | Normalized Shannon entropy $H_{\text{norm}}(p) = \frac{-\sum_a p(a)\log p(a)}{\log 5} \in [0, 1]$. |
| `epistemic_uncertainty` | float | Weighted sum of missing-landmark fraction ($0.55$), sensor noise ($0.30$), and belief staleness ($0.15$) $\in [0, 1]$. |
| `coordination_uncertainty` | float | Max severity of target-landmark contention ($0.65$) and collision proximity risk ($0.75 \cdot (1 - d/R_{\text{risk}})$) $\in [0, 1]$. |
| `uncertainty_score` | float | $0.30 H_{\text{norm}} + 0.15 (1 - (p_{(1)} - p_{(2)})) + 0.30 u_{\text{epistemic}} + 0.25 u_{\text{coord}} \in [0, 1]$. |
| `decision_confidence` | float | $p_{(1)} \cdot (1 - 0.55 u_{\text{epistemic}} - 0.35 u_{\text{coord}}) \in [0, 1]$. |
| `decision_reason` | string | Interpretable reason (`move_to_target_landmark`, `yield_conflict_after_comm`, `collision_avoidance`, `explore_missing_landmarks`, `hold_at_landmark`). |
| `decision_features` | JSON object | Desired force vector, target index/distance, and peer claim count. |
| `comm_decision_sent` | bool | Whether this agent transmitted one or more messages at timestep `t`. |
| `comm_decision_reason` | string | Specific trigger or silence reason (e.g., `target_conflict_alert`, `low_uncertainty_no_conflict`, `suppressed_by_cooldown_or_dedup`). |
| `influenced_by_messages` | bool | True iff counterfactual evaluation shows delivered messages changed `selected_action` or `intended_landmark_idx`. |
| `agent_pos_x_true`, `agent_pos_y_true` | float | Ground-truth world coordinates (external logger only, hidden from agents). |
| `nearest_landmark_dist_true` | float | True Euclidean distance to nearest landmark after physics step. |
| `assigned_landmark_dist_true` | float | True distance to agent's intended target landmark. |
| `step_collisions_agent` | int | Number of pairwise collisions (`dist < 0.30`) involving this agent at step `t`. |
| `step_conflicts_team` | int | Number of excess target claims ($\sum_l \max(0, \text{claimants}(l) - 1)$) across the team at step `t`. |
| `landmark_coverage_ratio` | float | Fraction of landmarks with $\min_i \|p_i - l_k\| < 0.1$. |
| `task_completed_step` | bool | True if `landmark_coverage_ratio == 1.0` at step `t`. |
| `env_reward` | float | Per-agent MPE2 reward at step `t` (`(1 - local_ratio) * global_reward + local_ratio * agent_reward`). |

---

## 4. `communication_events`

| Column | Type | Description |
|---|---|---|
| `message_id` | string | Unique message identifier (`<episode_id>_t<timestep>_m<seq>`). |
| `episode_id` | string | Foreign key to `episodes.episode_id`. |
| `timestep` | int | Transmission timestep. |
| `sender_agent` | string | Transmitting agent ID. |
| `receiver_agent` | string | Intended recipient agent ID (`!= sender_agent`). |
| `message_type` | string | `SHARE`, `REQUEST`, or `ALERT`. |
| `message_content` | JSON object | Structured payload containing sender position/velocity, target claim, known landmarks, or alert kind. |
| `communication_trigger` | string | Trigger name (e.g., `collision_risk_alert`, `target_conflict_alert`, `missing_landmark_request`, `high_uncertainty_share`, `continuous_broadcast`, `periodic_interval`). |
| `uncertainty_at_transmission` | float | Sender's `uncertainty_score` at the moment of transmission. |
| `payload_bytes` | int | UTF-8 byte length of compact JSON payload. |
| `message_cost` | float | $\text{base\_cost} + \text{per\_byte\_cost} \times \text{payload\_bytes}$. |
| `delivered` | bool | True if channel delivered the message to receiver's inbox. |
| `influenced_decision` | bool | True if counterfactual check at `t + 1` confirmed this message altered receiver's action or target. |

---

## 5. `episode_outcomes`

| Column | Type | Description |
|---|---|---|
| `total_episode_reward` | float | Sum of `env_reward` over all agents and all timesteps in the episode. |
| `average_agent_reward` | float | `total_episode_reward / number_of_agents`. |
| `task_success` | bool | True iff all landmarks are covered within `0.1` units at episode end. |
| `completion_time` | int | `episode_length` if `task_success` else `maximum_cycles`. |
| `final_landmark_coverage` | float | `landmark_coverage_ratio` at final timestep. |
| `total_collisions` | int | Total pairwise agent collisions summed across all timesteps. |
| `collision_frequency` | float | `total_collisions / episode_length`. |
| `total_conflicts` | int | Total target-landmark contention events summed across all timesteps. |
| `conflict_frequency` | float | `total_conflicts / episode_length`. |
| `total_messages_attempted` | int | Total messages generated by all agents in the episode. |
| `total_messages_delivered` | int | Total messages successfully delivered. |
| `messages_share`, `messages_request`, `messages_alert` | int | Attempted message counts broken down by `MessageType`. |
| `total_communication_cost` | float | Sum of `message_cost` across all attempted messages. |
| `message_influence_rate` | float | `influenced_delivered_messages / max(1, total_messages_delivered)`. |
| `coordination_efficiency` | float | $0.40 \cdot \text{coverage} + 0.25 \cdot \text{speed} + 0.20 \cdot \frac{1}{1 + \text{collision\_freq}} + 0.15 \cdot \frac{1}{1 + \text{cost\_per\_step}}$, where $\text{speed} = \frac{\text{max\_cycles} - \text{completion\_time} + 1}{\text{max\_cycles}}$ if `task_success` else $0$. |

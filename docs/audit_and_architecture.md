# Phase 1 Audit & Proposed Research Architecture

## 1. Audit of Existing Files

### 1.1 `main.py` (45 lines)
**Implemented:**
- Imports `simple_spread_v4` from `mpe2`.
- Initializes `simple_spread_v4.parallel_env(N=3, max_cycles=100, render_mode="human")`.
- Resets environment deterministically with `seed=42`.
- Inspects `observations["agent_0"]` (18-element continuous vector), `env.action_space("agent_0")` (`Discrete(5)`), and `env.agents` (`['agent_0', 'agent_1', 'agent_2']`).
- Executes parallel simulation loop sampling random actions via `env.action_space(agent).sample()` and printing per-step rewards until `env.agents` is empty.

**Not Yet Implemented in `main.py`:**
- Autonomous agent classes or intelligent decision policies.
- Observation parsing or local belief state.
- Uncertainty estimation or confidence scoring.
- Inter-agent communication protocol (`SHARE`, `REQUEST`, `ALERT`) or communication strategies.
- Episode/step logging, metrics computation, dataset generation, or comparative experiments.

### 1.2 `presentation_meeting/Research_Progress_Supervisor_Meeting.pptx` (6 slides)
- **Slide 1:** Defines the central research question (*"When should agents communicate to achieve reliable coordination without unnecessary communication?"*) and three core dimensions: **WHEN?**, **WHAT?**, and **WITH WHOM?**. Contrasts No Communication, Continuous Communication, and Selective Communication (marked proposed, not implemented).
- **Slide 2 & 3:** Documents the running `simple_spread_v4` baseline (3 agents, 3 landmarks, 100 max cycles, random actions, `Discrete(5)` action space, 18-D observations). Explicitly notes no learning or communication exists yet.
- **Slide 4:** Proposes modular per-agent pipeline (Observation, Decision-Making, Uncertainty Assessment, Communication Decision) connected via a Communication Layer supporting `share`, `request`, and `alert`. Outlines a 4-stage roadmap.
- **Slide 5:** Outlines the experimental plan comparing 4 strategies (`No Communication`, `Full/Continuous`, `Periodic`, `Selective/Uncertainty-Aware`) across task success, average reward, collision frequency, number of messages, communication cost, and completion time, using simulation-generated data from MPE2.
- **Slide 6:** Lists open supervisor discussion points (agent architecture, dataset strategy, environment scope, communication mechanism, agent specialization, feasibility).

## 2. Implemented vs. Missing Breakdown

| Component | Status | Notes |
|---|---|---|
| MPE2 `simple_spread_v4` environment | Implemented | Verified (`mpe2==1.2.0`, `pettingzoo==1.27.0`) |
| Seeded parallel loop & observation retrieval | Implemented | 18-D obs, `Discrete(5)` action space |
| Modular environment wrapper & scenario configs | Missing | Planned in `environment/` |
| Independent decentralized agent classes | Missing | Planned in `agents/` |
| Uncertainty & confidence estimator | Missing | Planned in `agents/uncertainty_estimator.py` |
| Communication layer (`SHARE`/`REQUEST`/`ALERT`) | Missing | Planned in `communication/` |
| Four communication strategies | Missing | `no_comm`, `continuous`, `periodic`, `selective` |
| Simulation dataset pipeline & validator | Missing | Planned in `dataset/` (Parquet, CSV, JSONL) |
| Matched experimental evaluation & plots | Missing | Planned in `experiments/` & `evaluation/` |
| Automated test suite & GitHub repository | Missing | Planned in `tests/` & GitHub setup |

## 3. Proposed Decentralized Architecture

1. **Environment Layer (`environment/`)**: Wraps `simple_spread_v4.parallel_env` without altering MPE2 physics or reward definitions. Supports configurable partial observability (`radius`, `knn_mode="masked"`), controlled initial spatial scenarios, and strict isolation of ground-truth metrics (only exposed to the external evaluation logger, never to agents).
2. **Agent Layer (`agents/`)**:
   - `ObservationProcessor`: Parses raw 18-D MPE2 observations, applies optional agent-local sensor noise, and fuses delivered messages into a local `WorldBelief`.
   - `DecisionModule`: Computes utilities over `Discrete(5)` actions (`noop, left, right, down, up`) via cooperative target selection and potential-field collision avoidance, producing genuine softmax `action_probabilities` and counterfactual no-message actions to empirically measure message influence.
   - `UncertaintyEstimator`: Quantifies decision entropy (normalized Shannon entropy), decision margin, epistemic uncertainty (unobserved landmarks, sensor noise, belief staleness), and coordination uncertainty (target contention, collision risk).
   - `CommunicationDecisionModule` & `MessageHandler`: Evaluates strategy policies (`no_comm`, `continuous`, `periodic`, `selective`) to determine WHEN, WHAT, and WITH WHOM to communicate, with cooldown/deduplication and logging of both transmissions and silence decisions.
3. **Communication Layer (`communication/`)**: Decentralized message bus transporting `SHARE`, `REQUEST`, and `ALERT` messages with configurable payload costs, rate limits, optional delivery probability, and JSONL event logging.

## 4. Proposed 5-Table Dataset Schema

1. `episodes` (`episodes.parquet`, `episodes.csv`): Episode metadata, seed, split, environment config, strategy, termination/truncation flags, episode length.
2. `agent_observations` (`agent_observations.parquet`, `agent_observations.csv`): Per-agent, per-timestep raw observation vector, parsed velocity/position, visibility counts, nearest distances, and local belief counts.
3. `agent_decisions` (`agent_decisions.parquet`, `agent_decisions.csv`): Per-agent, per-timestep selected/previous actions, `action_probabilities`, `decision_confidence`, `uncertainty_score` components, decision reasons, communication triggers/silence logs, and step-level ground-truth coordination indicators & rewards.
4. `communication_events` (`communication_events.jsonl`, `communication_events.parquet`, `communication_events.csv`): Attempted and delivered messages with `message_id`, `sender_agent`, `receiver_agent`, `message_type`, `message_content`, `communication_trigger`, `uncertainty_at_transmission`, `message_cost`, `delivered`, `influenced_decision`.
5. `episode_outcomes` (`episode_outcomes.parquet`, `episode_outcomes.csv`): Episode-level aggregated reward, task success, completion time, collision frequency, conflict frequency, message counts by type, communication cost, influence rate, and coordination efficiency.

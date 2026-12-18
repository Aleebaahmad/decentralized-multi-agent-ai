# Decentralized Multi Agent AI with Intelligent Selective Communication

A research-grade decentralized multi-agent framework built on **MPE2 Simple Spread** (`simple_spread_v4`) to investigate:

> **"When should agents communicate to achieve reliable coordination without unnecessary communication?"**

Across three core research dimensions:
1. **WHEN** should an agent communicate? (Uncertainty estimation, confidence scoring, conflict detection, and cooldown/anti-redundancy gating)
2. **WHAT** information should it share? (Typed `SHARE`, `REQUEST`, and `ALERT` messages)
3. **WITH WHOM** should it communicate? (Targeted peer selection for collision risk, target contention, and missing-landmark queries)

---

## Architecture Overview

Each autonomous agent operates strictly on its own local MPE2 observation and local `WorldBelief` without access to global world state or uncommunicated peer intentions:

- **Environment Layer (`environment/`)**: Wraps `mpe2.simple_spread_v4` without modifying underlying physics or rewards; supports `full_clean`, `partial_radius` (MPE2 native sensing radius + masked slots), `noisy_obs` (agent-local sensor noise), and `partial_and_noisy` regimes, plus deterministic initial spatial scenarios (`standard_uniform`, `clustered_agents`, `clustered_landmarks`, `symmetric_conflict`).
- **Agent Layer (`agents/`)**:
  - `ObservationProcessor`: Parses raw 18-D observations, applies optional local sensor noise, and fuses delivered messages into `WorldBelief`.
  - `RuleBasedDecisionModule`: Cooperative target selection and potential-field collision avoidance producing softmax `action_probabilities` over `Discrete(5)` and counterfactual no-message actions to empirically measure `influenced_by_messages`.
  - `UncertaintyEstimator`: Quantifies normalized Shannon action entropy, decision margin, epistemic uncertainty (missing landmarks, noise, staleness), and coordination uncertainty (target contention, collision risk).
  - `BaseAgent` & `RuleBasedAgent`: Modular interface ready for future RL-based policies.
- **Communication Layer (`communication/`)**:
  - `Message` (`SHARE`, `REQUEST`, `ALERT`) with deterministic byte-length payload costing (`base_cost + per_byte_cost * bytes`).
  - Four strategies: `no_comm`, `continuous`, `periodic`, and `selective`.
  - `CommunicationManager` & `MessageLogger`: Pure decentralized transport, configurable channel reliability, and full logging of both transmissions and remain-silent decisions.

---

## Project Structure

```text
decentralized-multi-agent-ai/
├── main.py                      # CLI & preserved legacy MPE2 random simulation (--legacy)
├── config/
│   ├── environment.yaml         # MPE2 Simple Spread & observation/uncertainty modes
│   ├── communication.yaml       # Channel costs & selective trigger thresholds
│   └── experiment.yaml          # Pilot, full dataset (5,200 eps), and test splits
├── agents/
│   ├── base_agent.py            # ObservationProcessor, WorldBelief, BaseAgent
│   ├── decision_module.py       # Cooperative rule-based policy & counterfactuals
│   ├── uncertainty_estimator.py # Entropy, epistemic & coordination uncertainty
│   └── rule_based_agent.py      # End-to-end decentralized agent
├── communication/
│   ├── message.py               # MessageType (SHARE/REQUEST/ALERT) & cost model
│   ├── communication_policies.py# no_comm, continuous, periodic, selective
│   ├── communication_manager.py # Decentralized transport & delivery simulation
│   └── message_logger.py        # Transmission + silence logger & JSONL export
├── environment/
│   ├── mpe_environment.py       # MPE2 parallel_env factory & YAML config loader
│   └── environment_wrapper.py   # Strict isolation + external ground-truth logger
├── dataset/
│   ├── generate_dataset.py      # Reproducible multi-process dataset generator
│   ├── validate_dataset.py      # Automated schema & integrity validator
│   └── feature_definitions.md   # Complete data dictionary & metric formulas
├── evaluation/
│   ├── metrics.py               # Episode runner and coordination_efficiency metric
│   └── visualizations.py        # Multi-panel comparison & Pareto tradeoff plots
├── visualization/
│   ├── dashboard.py             # Local dashboard API, dataset analytics & live runner
│   └── dashboard.html           # Interactive research monitoring interface
├── experiments/
│   ├── run_experiments.py       # Matched-seed comparative evaluation (test split)
│   ├── compare_strategies.py    # Strategy comparison CLI for generated datasets
│   └── statistical_analysis.py  # 95% t-CIs, paired t-tests, Wilcoxon tests
├── data/metadata/               # Dataset manifests (raw/processed binaries gitignored)
├── results/                     # Experimental summaries, statistical tests, & figures
├── tests/                       # Automated pytest suite (12 tests)
└── docs/                        # Audit & architecture documentation
```

---

## Quickstart

### 1. Environment Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Run Simulation & Tests

```powershell
# Run original MPE2 random-action baseline
python main.py --legacy

# Run decentralized selective-communication episode
python main.py --strategy selective --observation-mode partial_radius --seed 42

# Run full automated test suite
pytest tests/ -v
```

### 3. Generate & Validate the Simulation Dataset

Generated dataset files are excluded from Git due to size and can be reproduced deterministically:

```powershell
# Small pilot dataset (48 episodes)
python -m dataset.generate_dataset --mode pilot
python -m dataset.validate_dataset data/raw/pilot

# Full research dataset (5,200 episodes -> ~525k obs/decision rows, ~247k messages)
python -m dataset.generate_dataset --mode full --workers 8
python -m dataset.validate_dataset data/processed/full_dataset
```

See [dataset/feature_definitions.md](dataset/feature_definitions.md) for the complete schema of `episodes`, `agent_observations`, `agent_decisions`, `communication_events`, and `episode_outcomes`.

### 4. Run Comparative Experiments & Charts

```powershell
python -m experiments.run_experiments
python -m experiments.compare_strategies --split test
```

### 5. Launch the Interactive Research Dashboard

From the project root, start the local dashboard with the project virtual environment:

```powershell
.\venv\Scripts\python.exe -m visualization.dashboard
```

Open `http://127.0.0.1:8765` in a browser. The dashboard reads dataset record counts and historical episode traces from `data/processed/full_dataset`, and computes strategy summaries from those outcome rows. Its comparison-source control can instead use the matched-seed test outputs in `results/matched_experiment_outcomes.parquet`.

Use **Load saved trace** to inspect a recorded episode, or choose a strategy, observation mode, scenario, and seed and select **Run live episode**. Live runs call the existing `run_simulation_episode` implementation and retain per-step frames only for visualization; the existing CLI and dataset-generation paths do not retain those frames. The interface includes replay reset/playback-speed controls, event-by-event agent decision inspection, actual communication events, uncertainty traces, a filtered/paginated Parquet browser, and a same-seed live comparison of all four strategies.

The full generated dataset's episode schedule pairs each observation mode with only one scenario (`full_clean`/`standard_uniform`, `partial_radius`/`clustered_agents`, `noisy_obs`/`clustered_landmarks`, `partial_and_noisy`/`symmetric_conflict`). Therefore, cross-mode and cross-scenario comparisons are confounded in this dataset. The dashboard displays this limitation; use within-mode strategy comparisons with care and do not interpret mode/scenario breakdowns as isolated effects.

For the complete source audit, schemas, verified statistics, research limitations, and dashboard guide, see [docs/COMPLETE_PROJECT_AUDIT_AND_GUIDE.md](docs/COMPLETE_PROJECT_AUDIT_AND_GUIDE.md).

---

## Key Empirical Findings (Test Split)

On the **3,120-episode test split** (`data/processed/full_dataset`, 195 episodes per strategy and observation mode), each observation mode has only one associated scenario in the generated schedule:

| Observation Mode | Strategy | Task Success | Mean Reward | Collisions / Step | Messages / Ep | Comm Cost / Ep | Coord. Efficiency |
|---|---|---:|---:|---:|---:|---:|---:|
| `full_clean` | `no_comm` | 55.4% | -127.53 | 0.174 | 0.0 | 0.00 | 0.693 |
| `full_clean` | `continuous` | 99.0% | -29.64 | 0.055 | 117.9 | 27.28 | 0.852 |
| `full_clean` | `periodic` | 99.0% | -33.05 | 0.065 | 28.2 | 6.51 | 0.900 |
| `full_clean` | `selective` | **99.5%** | -31.72 | 0.062 | **19.7** | **3.47** | **0.917** |
| `partial_and_noisy` | `no_comm` | 23.1% | -171.93 | 0.203 | 0.0 | 0.00 | 0.539 |
| `partial_and_noisy` | `continuous` | 100.0% | -27.84 | 0.003 | 120.8 | 28.03 | 0.864 |
| `partial_and_noisy` | `periodic` | 100.0% | -29.39 | 0.014 | 27.3 | 6.28 | 0.913 |
| `partial_and_noisy` | `selective` | **100.0%** | -28.45 | **0.004** | **22.3** | **4.41** | **0.924** |

In matched `standard_uniform` tests (`n = 50` seeds per strategy/mode, `results/strategy_summary_ci95.csv`), selective communication increased the recorded per-message decision-influence rate compared to continuous broadcasting (`26.5%` vs `20.0%` in `full_clean`, paired Wilcoxon $p = 9.2\times10^{-5}$) while reducing communication cost. These matched seeds overlap a subset of full-dataset test seeds, so the two output products are not independent replications. The influence flag is assigned to all delivered messages in a received batch if the batch-level counterfactual action or target changes; interpret it as batch-associated attribution, not isolated per-message causality. Statistical comparisons use paired t-tests and Wilcoxon tests without multiple-comparison correction.

---

## Implemented vs. Planned Roadmap

- **Implemented:** Modular `simple_spread_v4` wrapper, cooperative rule-based decentralized agents, uncertainty & counterfactual influence estimation, `SHARE`/`REQUEST`/`ALERT` protocol, 4 communication strategies, validated 5,200-episode multi-format dataset (Parquet/CSV/JSONL), matched comparative experiments with statistical tests and charts, and the pytest unit/integration suite (run `pytest tests/ -v` for the current count).
- **Planned:** Multi-agent reinforcement learning (MARL) policies (e.g., QMIX/MAPPO) trained on the simulation pipeline and evaluated against the rule-based baseline.

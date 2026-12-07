
README.md:59:Training logs are generated locally and excluded by `.gitignore`.
entitygym/                  environment, ASR/caller simulation, policies, evaluation
scripts/                    training, evaluation, demos, traces, and calibration
models/                     saved PPO policies (including caller-holdout runs)
results/                     reported CSVs, compressed episode data, and plots
Training logs are generated locally and excluded by `.gitignore`.
tests/                       unit and integration tests
SPEC.md                      original problem statement and design criteria
RESULTS.md                   detailed analysis and simulator limitations
```

## Setup

# EntityGym

**An RL benchmark for deciding when a voice agent should verify an exact value.**

Voice agents often need to capture names, phone numbers, dates, email addresses, and IDs from speech. A wrong character can break the task, but checking every value adds friction and call time. EntityGym turns that tradeoff into a configurable Gymnasium environment and compares a learned PPO policy with fixed verification rules.

> **Scope:** EntityGym is a simulation and research prototype. It does not connect to a real speech recognizer, phone system, or caller. The results below describe the configured simulator and should not be read as evidence of real-world ASR performance.

## Results at a glance

The saved evaluation uses 5,000 held-out simulated calls per policy (19,956 entities), with evaluation seeds disjoint from training and baseline tuning. The strongest fixed scaffold, which always asks the caller to spell and then reads the value back, reached 98.6% exact-match accuracy at 16.75 seconds per entity. Across the trained PPO policies, the time penalty `λ` selects different points on the accuracy/time curve:

| Policy | Exact match | Seconds/entity | 95% bootstrap CI for accuracy |
|---|---:|---:|---:|
| NeverVerify | 77.6% | 0.00 | 76.9–78.3% |
| AlwaysSpellThenReadBack | 98.6% | 16.75 | 98.4–98.8% |
| PPO (`λ=0.4`) | 96.2% | 6.09 | 95.9–96.5% |
| PPO (`λ=0.2`) | 97.8% | 7.91 | 97.6–98.0% |
| PPO (`λ=0.1`) | 98.5% | 9.62 | 98.4–98.7% |
| PPO (`λ=0.05`) | 99.1% | 11.97 | 98.9–99.2% |
| PPO (`λ=0.02`) | 99.2% | 12.74 | 99.1–99.4% |

The project report also compares against tuned confidence and per-entity-type threshold baselines. The PPO points are reported as exceeding the tuned baseline frontier in this experiment. For example, PPO (`λ=0.2`) scored 97.8% at 7.91 seconds/entity; the best tuned baseline at that time scored 94.4%. The PPO policy trained without the `hard_to_recognize` caller profile retained similar performance when evaluated on that held-out profile.

![Held-out exact-match accuracy versus verification time](results/pareto.png)

For the full policy table, breakdowns, confidence intervals, plots, generalization analysis, and caveats, see [RESULTS.md](RESULTS.md). The experiment's design and success criteria are in [SPEC.md](SPEC.md).

## Problem and approach

The action an agent should take depends on what it heard and how useful another interaction is likely to be. A static rule can be wasteful on easy values, yet insufficient on difficult ones. This project tests whether a policy can allocate verification effort using the information available during a call.

Each Gymnasium episode represents a call containing several entities. For each entity, the policy receives an observation (including entity type, current ASR confidence, pass history, agreement, and noisy noise estimate) and chooses one of four actions:

- `ACCEPT` the current transcript.
- `READ_BACK` the transcript and ask for confirmation.
- `ASK_SPELL` for a spelling-based capture.
- `ASK_REPEAT` for another capture pass.

The simulator models configurable entity generators and normalization, ASR corruption and confidence, caller responses, line noise, and interaction time. Reward balances correct captures, incorrect captures, and elapsed seconds. PPO is trained once per configured time-cost penalty; the shared evaluator runs learned and baseline policies on held-out seeds.

## What is included

- Configurable Gymnasium environment for six value types: ZIP code, phone, date of birth, name, email, and alphanumeric ID.
- Simulated ASR, confidence, caller profiles, noise, and interaction timing.
- Fixed and threshold-based verification baselines, including per-type threshold tuning.
- PPO training and saved policy checkpoints.
- Held-out evaluation with call-level bootstrap confidence intervals, CSV tables, and plots.
- A caller-profile holdout experiment, calibration and episode-trace utilities, CLI demo, and pytest suite.

## Repository layout

```text
configs/default.yaml       simulator, reward, training, and evaluation settings
entitygym/                  environment, ASR/caller simulation, policies, evaluation
scripts/                    training, evaluation, demos, traces, and calibration
models/                     saved PPO policies (including caller-holdout runs)
results/                     reported CSVs, compressed episode data, and plots
Training logs are generated locally and excluded by `.gitignore`.
tests/                       unit and integration tests
SPEC.md                      original problem statement and design criteria
RESULTS.md                   detailed analysis and simulator limitations
```

## Setup

Requires Python 3.11 or newer. From the repository root:

```bash
python -m venv .venv
```

Activate the environment, then install the package and development dependencies:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1

python -m pip install -e ".[dev]"
```

## Reproduce and explore

Run the tests:

```bash
python -m pytest -q
```

Run a seeded example call, inspect episode traces, or measure simulator calibration:

```bash
python scripts/demo.py --seed 42
python scripts/trace_episodes.py --episodes 3
python scripts/measure_m1.py --n 10000
```

Train PPO policies and evaluate them against the baselines:

```bash
python scripts/train.py --sweep
python scripts/evaluate.py
```

A quicker evaluation for development is available with `python scripts/evaluate.py --quick`. To test transfer to a caller profile omitted from training:

```bash
python scripts/train.py --sweep --exclude-profiles hard_to_recognize --tag holdout
python scripts/generalization.py
```

The full default evaluation is much larger than the quick run. Training, baseline tuning, and held-out evaluation use configured seed streams; evaluation scores every policy on the same held-out calls. See `configs/default.yaml` and the script help (`--help`) for configurable run parameters.

## Limitations

The ASR channel, confidence scores, caller behavior, and time costs are synthetic assumptions. In particular, the simulator redraws recognition errors independently on each pass, which may overstate the benefit of asking again compared with correlated real-world ASR errors. The caller profiles are simplified, reward values are chosen for the experiment, and PPO training variance was not measured across multiple training seeds. No real users, audio, or production systems were evaluated. Detailed assumptions and further limitations are documented in [RESULTS.md](RESULTS.md).

## Project status

The simulator, Gymnasium environment, baseline/evaluation harness, PPO sweep, and results analysis are implemented. A real audio backend is listed as an optional future extension in the original spec; it is not part of this repository's experiment.







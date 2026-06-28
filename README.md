# Probabilistic Active Learning for Global Field Reconstruction

An autonomous agent explores an unknown 2D scalar field using a Gaussian
Process belief model and information-theoretic acquisition functions.  At each
step the agent selects the next observation point to maximise reconstruction
quality across the *entire* field, progressively building a probabilistic map
from noisy point measurements alone.

---

## Overview

The system is composed of three tightly coupled layers:

- **Environment** — a 2D grid containing a hidden scalar field (a normalised
  mixture of Gaussian bumps) that the agent can only probe through noisy
  observations.
- **Belief model** — a GPyTorch exact Gaussian Process that maintains a
  posterior mean and uncertainty surface, rebuilt analytically after every new
  observation.
- **Decision policy** — an acquisition function that scores every candidate
  grid point and selects the one that best serves the agent's exploration or
  exploitation objective, optionally penalised by travel distance.

Five agents are implemented and compared:

| Agent | Strategy | Objective |
|---|---|---|
| **Max Variance** | Greedy posterior-σ maximisation | Pure exploration — global uncertainty reduction |
| **IVR** | Global variance reduction look-ahead | Information-theoretic, vectorised over full grid |
| **Thompson Sampling** | Posterior-sample argmax | Implicit exploration–exploitation via sampling |
| **GP-UCB** | Upper confidence bound (μ + κσ) | Explicit exploration–exploitation trade-off |
| **Random** | Uniform random selection | Lower-bound baseline — no planning |

All agents support **dynamic travel cost regularization** via a pluggable scheduler function that modulates the movement penalty λ at every step.

---

## System Architecture Map
```text
probabilistic-active-learning/
│
├── core/ ──────────────────────────── # Core Math & Active Learning Modules
│   ├── __init__.py
│   ├── agents.py                     # Acquisition Policies (IVR, MaxVar, UCB, TS)
│   ├── cost_schedulers.py            # Pluggable Lambda Scheduler Functions
│   ├── environment.py                # Synthetic Gaussian Scalar Field Environment
│   ├── gp_model_gpytorch.py          # Vectorized GPyTorch Model Interface Wrap
│   ├── gp_factory.py                 # Backend Instantiation Layer
│   ├── metrics.py                    # Reconstruction Trackers (MAE, RMSE, NLPD)
│   └── experiment.py                 # Multi-Seed Production Simulation Loops
│
├── utils/ ─────────────────────────── # Automation & Architectural MLOps
│   ├── __init__.py
│   ├── archive_run.py                # Non-volatile Data & Configuration Archiving
│   ├── build_lambda_dataset.py       # Step-level offline dataset for learned lambda scheduling
│   ├── train_lambda_model.py         # Baseline regression model for lambda prediction
│   ├── run_sweep.py                  # Multi-Parameter Lambda Constraints Sweeper
│   └── plot.py                       # Pareto Frontier & Metrics Plotting Engines
│
├── results/ ───────────────────────── # Current Working Data Target (Git Ignored)
├── archive_results/ ───────────────── # Frozen Milestone Data Repositories (Git Ignored)
│
├── config.py ──────────────────────── # Global Hyperparameters & Framework Settings
├── main.py ────────────────────────── # Primary Simulation Execution Entry Point
├── run.sh ─────────────────────────── # Shell Automation Routine
├── requirements.txt                  # Python Dependency Specifications
└── README.md                         # Framework System Documentation
```

**Execution flow when `python main.py` is invoked:**

1. Parse CLI flags (`--steps`, `--seeds`), override `config.N_STEPS` / `config.N_SEEDS` if supplied.
2. Print a configuration banner (backend, grid size, seeds, λ, etc.).
3. Call `run_all_experiments()` — for each registered agent variant, run
   `N_SEEDS` independent episodes. Each episode creates a fresh
   environment, GP model, and agent, then loops for `N_STEPS` iterations
   of: select → move → observe → GP update → record metrics.
   At every selection step, `BaseAgent._apply_movement_cost()` evaluates the
   assigned `lambda_scheduler` to obtain the current λ before scoring candidates.
4. Serialise raw per-episode dictionaries to `results/data/<Agent>_raw.npy`.
5. Call `generate_all_figures()` to render publication-quality PNG charts.
6. Print a runtime summary and list of generated figure files.

---

## Installation

```bash
git clone git@github.com:Chouaib-Djerdi/probabilistic-active-learning.git
cd probabilistic-active-learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

```bash
# Full experiment (200 steps × 20 seeds)
python main.py

# Quick integration test (20 steps, 1 seed)
python main.py --steps 20 --seeds 1

# Via the shell wrapper
bash run.sh
bash run.sh --steps 20
```

All figures are written to `results/figures/` and raw episode data to
`results/data/`.  See [results/RESULTS.md](results/RESULTS.md) for a
description of every figure.

### Automated Archival Framework

To snapshot a completed experiment run, use the automated archiver:

```bash
python utils/archive_run.py <folder_name>
```

This utility performs the following:
- Snapshots `config.py` into `config_snapshot.py`.
- Copies all binary arrays and figures from the `results/` directory.
- Parses the `.npy` data vectors to compute final metrics across seeds.
- Compiles an automated Markdown summary report directly inside `archive_results/<folder_name>/run_summary.md`.

### CLI Flags

| Flag | Type | Default | Effect |
|---|---|---|---|
| `--steps N` | int | `None` (uses `config.N_STEPS`) | Override the observation budget per episode |
| `--seeds N` | int | `None` (uses `config.N_SEEDS`) | Override the number of independent seeds |

### Key Hyperparameters (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `GRID_SIZE` | 30 | Grid cells per side (30 × 30 = 900 cells) |
| `N_STEPS` | 200 | Observation budget per episode |
| `N_SEEDS` | 20 | Independent runs for averaging |
| `N_GAUSSIANS` | 8 | Gaussian bumps in the hidden field |
| `NOISE_STD` | 0.1 | Standard deviation of observation noise |
| `GP_BACKEND` | `"gpytorch"` | GP implementation backend |
| `GP_LENGTH_SCALE` | 0.19 | Fixed RBF kernel length-scale |
| `GP_TIMING_VERBOSE` | `False` | Print per-update GP fit times |
| `LAMBDA_COST` | 1.0 | Global movement penalty weight — resolved dynamically by cost schedulers at each step |

---

## Evaluation Metrics

Three metrics are recorded at every step of every episode:

| Metric | Formula | Measures |
|---|---|---|
| **MAE** | `mean(\|μ(x) − f(x)\|)` | Average reconstruction error across the grid |
| **RMSE** | `√mean((μ(x) − f(x))²)` | Root mean squared reconstruction error |
| **NLPD** | `mean(0.5·log(2πσ²) + (f−μ)²/2σ²)` | Uncertainty calibration — lower is better |

Additionally, **cumulative Euclidean distance** is tracked to measure
navigational efficiency (total path length).

---

## How to Add a New Exploration Agent

Follow these steps to integrate a custom acquisition function:

### Step 1 — Create the agent class (`core/agents.py`)

Subclass `BaseAgent` and implement `select_next()`:

```python
class MyCustomAgent(BaseAgent):
    """One-line description of the strategy."""

    def select_next(self, all_coords, gp_model):
        # 1. Query the GP belief
        mean, std = gp_model.predict(all_coords)

        # 2. Compute your acquisition score per candidate
        score = ...  # your custom logic here

        # 3. Apply movement cost penalty (uses self.lambda_scheduler)
        adjusted = self._apply_movement_cost(score, all_coords, gp_model)

        # 4. Return the best candidate coordinate
        return all_coords[np.argmax(adjusted)]
```

The GP model exposes these methods for your acquisition function:
- `predict(coords)` → `(mean, std)` arrays of shape `(N,)`
- `sample_posterior(coords)` → one posterior draw, shape `(N,)`

### Step 2 — Register the agent in `core/experiment.py`

Add an entry to the `agent_configs` list inside `run_all_experiments()`.
Pass a `lambda_scheduler` callable from `core/cost_schedulers.py`:

```python
from core import cost_schedulers

agent_configs = [
    # ... existing agents ...
    (MyCustomAgent, 'MyCustom', {
        **shared_kwargs,
        'lambda_scheduler': cost_schedulers.static_lambda_scheduler,
    }),
]
```

If your agent's `__init__` takes extra parameters (like GP-UCB's `kappa`),
pass them in the kwargs dict.

### Step 3 — Run and verify

```bash
python main.py --steps 20 --seeds 1   # quick smoke test
python main.py                         # full evaluation
```

Your agent will automatically appear in all metric curves, the summary
table, and the distance bar chart. Colors and labels are assigned
dynamically by `utils/plot.py` — no manual registration required.

---

## How to Add a New Cost Scheduler

Cost schedulers live in `core/cost_schedulers.py` and control how the
movement penalty λ evolves over an episode. They are plain callables
with a fixed three-argument signature:

```python
def my_scheduler(step, total_steps, gp_model):
    """
    Args:
        step        (int):      Current step index (0-indexed).
        total_steps (int):      Total episode budget (config.N_STEPS).
        gp_model    (GPModel):  Current GP belief — available for
                                uncertainty-aware or adaptive schedules.

    Returns:
        float: The lambda value to apply at this step.
    """
    return ...  # your schedule logic
```

Two schedulers are provided out of the box:

| Scheduler | Behaviour |
|---|---|
| `static_lambda_scheduler` | Returns `config.LAMBDA_COST` at every step — fixed penalty throughout the episode |
| `budget_decay_lambda_scheduler` | Linearly scales 0 → `config.LAMBDA_COST` — wide early exploration, tightening regularization near the deadline |

To use a custom scheduler, define it in `core/cost_schedulers.py` and
pass it as `lambda_scheduler=my_scheduler` when registering the agent
in `core/experiment.py`. The scheduler receives the live `gp_model`
object at every call, enabling adaptive strategies that react to the
current state of the posterior (e.g. entropy-based or variance-threshold
triggers).

### Learned Lambda Scheduler Dataset

The project also includes an offline dataset builder for training a learned,
step-wise lambda scheduler from many IVR episodes.

Run it with:

```bash
python utils/build_lambda_dataset.py --steps 200 --seeds 20
```

The builder creates a fresh environment for each seed, runs IVR as the
behaviour policy, and writes one CSV row per step to
`results/data/lambda_dataset.csv` plus a metadata file at
`results/data/lambda_dataset_meta.json`.

Each row stores the state before action selection, including:

- normalized step index
- remaining budget ratio
- cumulative path distance
- current position `(x, y)` and normalized grid position
- visited point count and visited ratio
- posterior mean and posterior uncertainty summaries

The target is a continuous label `best_lambda` in `[0, 1]`. It is produced by
evaluating a small candidate grid of λ values for the current step, simulating
the next IVR decision under each candidate, and choosing the λ whose
one-step outcome gives the best trade-off between reconstruction error,
posterior uncertainty, and movement cost.

This dataset is the first stage of the learned scheduler pipeline. The next
stage is a regression model that predicts λ online at each step during an
episode.

### Train the Lambda Regressor

Once the dataset exists, train the baseline model with:

```bash
python utils/train_lambda_model.py --dataset results/data/lambda_dataset.csv --model-dir results/lambda_model
```

The trainer splits episodes by seed so that train, validation, and test do not
share trajectories. It fits a simple random-forest regressor, clamps
predictions to `[0, 1]`, and writes the fitted artifact to
`results/lambda_model/lambda_regressor.pkl` with metrics in
`results/lambda_model/lambda_regressor_metrics.json`.

Only the pre-action features are used for prediction. Logging-only columns such
as `selected_x`, `obs_noisy`, and `next_posterior_*` remain in the CSV for
analysis, but they are excluded from the regressor input set.


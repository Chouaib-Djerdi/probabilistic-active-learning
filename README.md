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

Four agents are evaluated and compared:

| Agent | Strategy | Objective |
|---|---|---|
| **Max Variance** | Greedy posterior-σ maximisation | Pure exploration — global uncertainty reduction |
| **Thompson Sampling** | Posterior-sample argmax | Implicit exploration–exploitation via sampling |
| **GP-UCB** | Upper confidence bound (μ + κσ) | Explicit exploration–exploitation trade-off |
| **Random** | Uniform random selection | Lower-bound baseline — no planning |

---

## System Architecture Map
```text
probabilistic-active-learning/
│
├── core/ ──────────────────────────── # Core Math & Active Learning Modules
│   ├── __init__.py
│   ├── agents.py                     # Acquisition Policies (IVR, MaxVar, UCB, TS)
│   ├── environment.py                # Synthetic Gaussian Scalar Field Environment
│   ├── gp_model_gpytorch.py          # Vectorized GPyTorch Model Interface Wrap
│   ├── gp_factory.py                 # Backend Instantiation Layer
│   ├── metrics.py                    # Reconstruction Trackers (MAE, RMSE, NLPD)
│   └── experiment.py                 # Multi-Seed Production Simulation Loops
│
├── utils/ ─────────────────────────── # Automation & Architectural MLOps
│   ├── __init__.py
│   ├── archive_run.py                # Non-volatile Data & Configuration Archiving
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

1. Parse CLI flags (`--steps`), override `config.N_STEPS` if supplied.
2. Print a configuration banner (backend, grid size, seeds, etc.).
3. Call `run_all_experiments()` — for each of the 4 agents, run
   `N_SEEDS` independent episodes. Each episode creates a fresh
   environment, GP model, and agent, then loops for `N_STEPS` iterations
   of: select → move → observe → GP update → record metrics.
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
# Full experiment (200 steps × 20 seeds × 4 agents)
python main.py

# Quick integration test
python main.py --steps 20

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
| `LAMBDA_COST` | 0.0 | Movement cost weight (0 = pure information seeker) |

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

        # 3. Apply movement cost penalty (uses self.lambda_cost)
        adjusted = self._apply_movement_cost(score, all_coords)

        # 4. Return the best candidate coordinate
        return all_coords[np.argmax(adjusted)]
```

The GP model exposes these methods for your acquisition function:
- `predict(coords)` → `(mean, std)` arrays of shape `(N,)`
- `sample_posterior(coords)` → one posterior draw, shape `(N,)`

### Step 2 — Register the agent in `core/experiment.py`

Add an entry to the `agent_configs` list inside `run_all_experiments()`:

```python
agent_configs = [
    # ... existing agents ...
    (MyCustomAgent, 'MyCustom', {**shared_kwargs, 'lambda_cost': config.LAMBDA_COST}),
]
```

If your agent's `__init__` takes extra parameters (like GP-UCB's `kappa`),
pass them in the kwargs dict.

### Step 3 — Add a colour and label in `utils/plot.py`

Update the `_COLORS` and `_LABELS` dictionaries so your agent renders
with a distinct colour and human-readable name in all charts:

```python
_COLORS = {
    # ... existing entries ...
    'MyCustom': '#9467bd',   # muted purple
}
_LABELS = {
    # ... existing entries ...
    'MyCustom': 'My Custom Agent',
}
```

### Step 4 — Run and verify

```bash
python main.py --steps 20   # quick test
python main.py               # full evaluation
```

Your agent will automatically appear in all metric curves, the summary
table, the distance bar chart, and the ablation study.


# Probabilistic Active Learning for Adaptive Decision-Making in Autonomous Robotics

This project implements a probabilistic active learning system in which an autonomous agent
explores an unknown 2D environment by maintaining a Gaussian Process belief model and making
adaptive decisions using Thompson Sampling. At each step the agent selects the next observation
point by trading off expected information gain against movement cost, progressively building
a probabilistic map of a hidden scalar field from noisy point measurements alone.

## Overview

The system is composed of three tightly coupled layers:

- **Environment** — a 2D grid containing a hidden scalar field (a mixture of Gaussian bumps)
  that the agent can only probe through noisy observations.
- **Belief model** — a Gaussian Process that maintains a posterior mean and uncertainty surface,
  updated incrementally after every new observation.
- **Decision policy** — Thompson Sampling draws a plausible realization from the GP posterior
  and selects the candidate point with the highest value after penalizing travel distance.

Three agents are evaluated and compared:

| Agent | Strategy |
|---|---|
| **Thompson Sampling** | Proposed method — posterior sampling with movement penalty |
| **GP-UCB** | Principled baseline — upper confidence bound acquisition |
| **Random** | Lower bound — uniform random exploration |

## Project Structure

```
probabilistic-active-learning/
├── main.py                 # Single entry point — runs the full pipeline
├── run.sh                  # Convenience wrapper: bash run.sh [--steps N]
├── config.py               # All experiment hyperparameters
├── environment.py          # 2D scalar field with noisy observation model
├── gp_model.py             # Gaussian Process belief model
├── agents.py               # Thompson Sampling, GP-UCB, and Random agents
├── experiment.py           # Multi-seed episode loop and metric collection
├── plot.py                 # Publication-quality figure generation
├── requirements.txt        # Pinned Python dependencies
└── results/
    ├── RESULTS.md          # Description of every generated figure
    ├── figures/            # Generated plots (PNG)
    │   ├── reconstruction_curves.png   # Primary result: MAE vs step
    │   ├── uncertainty_curves.png      # Total uncertainty reduction
    │   ├── coverage_curves.png         # Map coverage over time
    │   ├── distance_comparison.png     # Navigational efficiency bar chart
    │   ├── gp_state_step025.png        # GP belief at step 25 (seed 0, TS)
    │   ├── gp_state_step100.png        # GP belief at step 100 (seed 0, TS)
    │   ├── gp_state_step200.png        # GP belief at step 200 (seed 0, TS)
    │   ├── exploration_sequence.png    # Four-panel path progression
    │   └── true_field.png              # Ground truth scalar field
    └── data/               # Serialised raw results (.npy, one per agent)
```

## Installation

```bash
git clone git@github.com:Chouaib-Djerdi/probabilistic-active-learning.git
cd probabilistic-active-learning
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Full experiment (200 steps × 20 seeds × 3 agents, ~5 minutes)
python main.py

# Quick integration test (~15 seconds)
python main.py --steps 20

# Via the shell wrapper
bash run.sh
bash run.sh --steps 20
```

All figures are written to `results/figures/` and raw episode data to `results/data/`.
See [results/RESULTS.md](results/RESULTS.md) for a description of every figure.

### Key hyperparameters (`config.py`)

| Parameter | Default | Description |
|---|---|---|
| `GRID_SIZE` | 30 | Grid cells per side (30 × 30 = 900 cells) |
| `N_STEPS` | 200 | Observation budget per episode |
| `N_SEEDS` | 20 | Independent runs for averaging |
| `N_GAUSSIANS` | 8 | Gaussian bumps in the hidden field |
| `NOISE_STD` | 0.1 | Standard deviation of observation noise |
| `LAMBDA_COST` | 0.0 | Movement cost weight (0 = disabled) |
| `COVERAGE_THRESHOLD` | 0.1 | Posterior σ below which a cell is "covered" |
| `COVERAGE_TARGET` | 0.90 | Fraction of cells that must be covered |

## Results

Thompson Sampling achieves the lowest reconstruction error at every checkpoint across
20 independent random environments (200 steps, 30 × 30 grid, 8-Gaussian field):

| Agent | Recon. Error @25 | Recon. Error @100 | Recon. Error @200 |
|---|---|---|---|
| **Thompson Sampling** | **0.143 ± 0.039** | **0.090 ± 0.011** | **0.083 ± 0.008** |
| GP-UCB | 0.176 ± 0.053 | 0.110 ± 0.024 | 0.097 ± 0.019 |
| Random | 0.131 ± 0.022 | 0.100 ± 0.010 | 0.092 ± 0.006 |

See `results/figures/reconstruction_curves.png` for the full learning curves.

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
├── config.py               # All experiment hyperparameters
├── requirements.txt        # Pinned Python dependencies
├── results/
│   ├── figures/            # Generated plots and animations
│   └── data/               # Saved numerical results (.npy)
└── README.md
```

## Installation

```bash
git clone git@github.com:Chouaib-Djerdi/probabilistic-active-learning.git
cd probabilistic-active-learning
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
# Run all experiments (to be added)
python main.py
```

## Results

_To be completed after experiments are run._

## References

_To be completed._

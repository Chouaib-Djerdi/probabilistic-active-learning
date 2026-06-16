"""Probabilistic Active Learning — main experiment entry point.

This script runs the full comparison between MaxVariance, Thompson Sampling,
GP-UCB, and Random exploration agents on a 2D scalar field reconstruction
task.  It orchestrates four stages in sequence:

    1. Configuration — optional CLI override of N_STEPS for quick runs.
    2. Experiment    — multi-seed episode loop for all four agents,
                       producing per-step metric arrays (MAE, RMSE, NLPD)
                       and raw results serialised to results/data/.
    3. Visualisation — publication-quality figures written to
                       results/figures/.
    4. Summary       — total runtime and a list of every generated file.

Usage
-----
    python main.py              # full experiment (config.N_STEPS steps)
    python main.py --steps 20   # quick smoke-test run

Dependencies
------------
All dependencies are listed in requirements.txt.  Activate the virtual
environment before running:

    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
"""

import argparse
import os
import time

import numpy as np

import config
from core.environment import ScalarFieldEnvironment
from core.experiment import run_all_experiments
from core.gp_factory import backend_device_description
from utils.plot import generate_all_figures


def _parse_args():
    """Parse command-line arguments.

    Returns:
        argparse.Namespace: Parsed arguments with attribute ``steps``
            (int or None).
    """
    parser = argparse.ArgumentParser(
        description="Run the probabilistic active learning experiment.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--steps",
        type=int,
        default=None,
        metavar="N",
        help="Override config.N_STEPS for a quick test run.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        default=None,
        metavar="N",
        help="Override config.N_SEEDS for a quick test run.",
    )
    return parser.parse_args()


def _print_banner(n_steps):
    """Print a startup banner listing every active configuration parameter.

    Args:
        n_steps (int): The effective N_STEPS that will be used (may differ
            from config.N_STEPS if --steps was supplied).
    """
    width = 60
    print("=" * width)
    print("  Probabilistic Active Learning — Experiment Runner")
    print("=" * width)
    print(f"  {'GP backend / device':<28} {backend_device_description()}")
    print(f"  {'Grid size':<28} {config.GRID_SIZE} × {config.GRID_SIZE}"
          f"  ({config.GRID_SIZE ** 2} cells)")
    print(f"  {'Gaussians in field':<28} {config.N_GAUSSIANS}")
    print(f"  {'Observation noise std':<28} {config.NOISE_STD}")
    print(f"  {'Steps per episode':<28} {n_steps}")
    print(f"  {'Independent seeds':<28} {config.N_SEEDS}")
    print(f"  {'Movement cost λ':<28} {config.LAMBDA_COST}")
    print(f"  {'Global random seed':<28} {config.RANDOM_STATE}")
    print(f"  {'Results directory':<28} {config.RESULTS_DIR}")
    print("=" * width)
    print()


def _make_dirs():
    """Create output directories if they do not already exist."""
    os.makedirs(config.FIGURES_DIR, exist_ok=True)
    os.makedirs(config.DATA_DIR,    exist_ok=True)


def _print_summary(start_time):
    """Print total runtime, results path, and a list of generated figures.

    Args:
        start_time (float): Unix timestamp recorded at script startup,
            obtained from ``time.time()``.
    """
    elapsed = time.time() - start_time
    minutes, seconds = divmod(int(elapsed), 60)

    print()
    print("=" * 60)
    print("  Experiment complete")
    print("=" * 60)
    print(f"  {'Total runtime':<28} {minutes}m {seconds:02d}s")
    print(f"  {'Results saved to':<28} {os.path.abspath(config.RESULTS_DIR)}")
    print()

    figures = sorted(
        f for f in os.listdir(config.FIGURES_DIR)
        if f.endswith(".png")
    )
    if figures:
        print(f"  Generated figures ({len(figures)}):")
        for fname in figures:
            fpath = os.path.join(config.FIGURES_DIR, fname)
            size_kb = os.path.getsize(fpath) // 1024
            print(f"    {fname:<40} {size_kb:>4} KB")
    else:
        print("  No figures found in", config.FIGURES_DIR)

    print("=" * 60)


def main():
    """Run the full active learning experiment pipeline."""
    start_time = time.time()
    args = _parse_args()

    # --- Apply CLI override before anything else reads config.N_STEPS ---
    if args.steps is not None:
        config.N_STEPS = args.steps
    if args.seeds is not None:
        config.N_SEEDS = args.seeds

    _print_banner(config.N_STEPS)
    _make_dirs()

    # Seed numpy's global RNG for any code that uses it (e.g. RandomAgent).
    np.random.seed(config.RANDOM_STATE)

    # --- Run experiment ---
    print("Running experiment ...")
    results = run_all_experiments()

    # --- Visualisation ---
    print("\nGenerating figures ...")
    # Seed 0 environment gives a concrete, reproducible field for the true-
    # field figure and GP-state panels.
    env_sample = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=0,
    )
    generate_all_figures(results, env_sample)

    _print_summary(start_time)


if __name__ == "__main__":
    main()

"""Full experiment runner: multi-seed episode loop, metric collection, and result serialization."""

import os

import numpy as np
from tqdm import tqdm

import config
from environment import ScalarFieldEnvironment
from gp_model import GPModel
from agents import (
    ThompsonSamplingAgent,
    GPUCBAgent,
    ExpectedImprovementAgent,
    RandomAgent,
)


def run_single_episode(agent_class, agent_kwargs, seed):
    """Run one active-learning episode and return per-step metrics.

    The episode proceeds for exactly ``config.N_STEPS`` steps.  At every step
    the agent picks the next grid point, moves to it, receives a noisy
    observation, and the GP belief is updated.  Three scalar metrics are
    recorded immediately after each GP update.

    Args:
        agent_class  (type):  One of ThompsonSamplingAgent, GPUCBAgent,
                              or RandomAgent.
        agent_kwargs (dict):  Keyword arguments forwarded to the agent
                              constructor (must NOT include ``environment``
                              — it is created internally).
        seed         (int):   RNG seed controlling both the field layout and
                              the observation noise for this episode.

    Returns:
        dict: Contains the following keys:

            * ``'uncertainty'``  – np.ndarray, shape (N_STEPS,): sum of
              posterior std over every grid cell after each step.
            * ``'coverage'``     – np.ndarray, shape (N_STEPS,): fraction of
              cells with std < ``config.COVERAGE_THRESHOLD`` after each step.
            * ``'distance'``     – np.ndarray, shape (N_STEPS,): cumulative
              Euclidean path length after each step.
            * ``'reconstruction_error'`` – np.ndarray, shape (N_STEPS,): mean
              absolute error between GP posterior mean and the true field,
              both flattened to 1-D, after each step.
            * ``'steps_to_coverage'`` – int: first step (1-indexed) at which
              coverage >= ``config.COVERAGE_TARGET``; ``config.N_STEPS`` if
              the target is never reached.
            * ``'final_mean_map'``        – np.ndarray, shape (G, G).
            * ``'final_uncertainty_map'`` – np.ndarray, shape (G, G).
            * ``'path'``   – np.ndarray, shape (N_STEPS + 1, 2).
            * ``'seed'``   – int: the seed used for this episode.
    """
    # --- Instantiate components ---
    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=seed,
    )
    gp    = GPModel()
    agent = agent_class(environment=env, **agent_kwargs)

    all_coords       = env.get_all_coords()        # (N, 2), fixed throughout the episode
    true_field_flat  = env.get_true_field().ravel() # (N,)  ground truth for MAE; never given to agent

    # --- Per-step metric buffers ---
    uncertainty_curve    = np.zeros(config.N_STEPS)
    coverage_curve       = np.zeros(config.N_STEPS)
    distance_curve       = np.zeros(config.N_STEPS)
    reconstruction_curve = np.zeros(config.N_STEPS)

    steps_to_coverage = config.N_STEPS  # pessimistic default: target never reached
    cumulative_dist   = 0.0
    gp_snapshots      = {}             # keyed by 1-indexed step number

    # Steps at which to freeze a full GP state snapshot (mean map, uncertainty map, path).
    _SNAPSHOT_STEPS = {25, 100, config.N_STEPS}

    for step in range(config.N_STEPS):
        prev_pos = agent.current_position.copy()  # snapshot before move

        # --- Decision and movement ---
        coord = agent.select_next(all_coords, gp)
        agent.move(coord)

        # --- Observation and belief update ---
        noisy_obs, _ = env.observe(coord)   # true value discarded — agent must not use it
        gp.update(coord, noisy_obs)

        # --- Metrics (computed after GP update so they reflect the new belief) ---
        mean, std = gp.predict(all_coords)

        uncertainty_curve[step]    = std.sum()                                    # total residual uncertainty
        coverage_curve[step]       = np.mean(std < config.COVERAGE_THRESHOLD)     # fraction of resolved cells
        cumulative_dist           += np.linalg.norm(coord - prev_pos)            # Euclidean step length
        distance_curve[step]       = cumulative_dist
        reconstruction_curve[step] = np.mean(np.abs(mean - true_field_flat))     # MAE vs ground truth

        # Record the first step at which the coverage target is met.
        if (steps_to_coverage == config.N_STEPS
                and coverage_curve[step] >= config.COVERAGE_TARGET):
            steps_to_coverage = step + 1  # 1-indexed: "reached after N observations"

        # Freeze a GP state snapshot at the designated steps (1-indexed).
        if (step + 1) in _SNAPSHOT_STEPS:
            gp_snapshots[step + 1] = {
                'mean_map':        gp.get_mean_map(all_coords, config.GRID_SIZE),
                'uncertainty_map': gp.get_uncertainty_map(all_coords, config.GRID_SIZE),
                'path':            agent.get_path().copy(),
            }

    return {
        'uncertainty':            uncertainty_curve,
        'coverage':               coverage_curve,
        'distance':               distance_curve,
        'reconstruction_error':   reconstruction_curve,
        'steps_to_coverage':      steps_to_coverage,
        'final_mean_map':         gp.get_mean_map(all_coords, config.GRID_SIZE),
        'final_uncertainty_map':  gp.get_uncertainty_map(all_coords, config.GRID_SIZE),
        'path':                   agent.get_path(),
        'gp_snapshots':           gp_snapshots,
        'seed':                   seed,
    }


def run_experiment(agent_class, agent_name, agent_kwargs):
    """Run ``config.N_SEEDS`` independent episodes and aggregate results.

    Each seed produces an independent scalar field and independent observation
    noise, so averaging across seeds gives a robust estimate of agent
    performance that is not specific to any one environment instance.

    Args:
        agent_class  (type):  Agent class to instantiate per episode.
        agent_name   (str):   Human-readable label used for the progress bar
                              and the output filename.
        agent_kwargs (dict):  Constructor kwargs forwarded to the agent
                              (excluding ``environment``).

    Returns:
        dict: Summary statistics and raw episode results:

            * ``'uncertainty_mean'`` / ``'uncertainty_std'`` – (N_STEPS,)
            * ``'coverage_mean'``    / ``'coverage_std'``    – (N_STEPS,)
            * ``'distance_mean'``    / ``'distance_std'``    – (N_STEPS,)
            * ``'reconstruction_error_mean'`` / ``'reconstruction_error_std'`` – (N_STEPS,)
            * ``'steps_to_coverage_mean'`` / ``'steps_to_coverage_std'`` – scalar
            * ``'raw'`` – list of per-episode result dicts (length N_SEEDS)
    """
    raw_results = []
    for seed in tqdm(range(config.N_SEEDS), desc=f"{agent_name:<20}", unit="seed"):
        episode = run_single_episode(agent_class, agent_kwargs, seed)
        raw_results.append(episode)

    # Stack per-seed curves into (N_SEEDS, N_STEPS) matrices for easy aggregation.
    uncertainty   = np.array([r['uncertainty']          for r in raw_results])
    coverage      = np.array([r['coverage']             for r in raw_results])
    distance      = np.array([r['distance']             for r in raw_results])
    recon_error   = np.array([r['reconstruction_error'] for r in raw_results])
    steps_cov     = np.array([r['steps_to_coverage']    for r in raw_results])

    # Persist raw episode data so figures can be regenerated without re-running.
    os.makedirs(config.DATA_DIR, exist_ok=True)
    save_path = os.path.join(config.DATA_DIR, f"{agent_name}_raw.npy")
    np.save(save_path, raw_results, allow_pickle=True)  # list of dicts requires allow_pickle

    return {
        'uncertainty_mean':            uncertainty.mean(axis=0),
        'uncertainty_std':             uncertainty.std(axis=0),
        'coverage_mean':               coverage.mean(axis=0),
        'coverage_std':                coverage.std(axis=0),
        'distance_mean':               distance.mean(axis=0),
        'distance_std':                distance.std(axis=0),
        'reconstruction_error_mean':   recon_error.mean(axis=0),
        'reconstruction_error_std':    recon_error.std(axis=0),
        'steps_to_coverage_mean':      float(steps_cov.mean()),
        'steps_to_coverage_std':       float(steps_cov.std()),
        'raw':                         raw_results,
    }


def run_all_experiments():
    """Run the full comparison: Thompson Sampling, GP-UCB, and Random agents.

    Each agent is evaluated on ``config.N_SEEDS`` independent environments.
    Results are saved to ``config.DATA_DIR`` and a summary table is printed.

    Note: RandomAgent uses ``lambda_cost=0.0`` because a memoryless agent
    has no planned trajectory — penalising distance would be meaningless.

    Returns:
        dict: Keyed by agent name (``'ThompsonSampling'``, ``'GP_UCB'``,
              ``'Random'``); each value is the dict returned by
              ``run_experiment``.
    """
    shared_kwargs = {'grid_size': config.GRID_SIZE}

    agent_configs = [
        (ThompsonSamplingAgent, 'ThompsonSampling', {**shared_kwargs, 'lambda_cost': config.LAMBDA_COST}),
        (GPUCBAgent,            'GP_UCB',           {**shared_kwargs, 'lambda_cost': config.LAMBDA_COST, 'kappa': 2.0}),
        (ExpectedImprovementAgent, 'ExpectedImprovement', {**shared_kwargs, 'lambda_cost': config.LAMBDA_COST, 'xi': 0.01}),
        # lambda_cost=0.0: a memoryless random agent has no notion of planned trajectory
        (RandomAgent,           'Random',           {**shared_kwargs, 'lambda_cost': 0.0}),
    ]

    all_results = {}
    for agent_class, agent_name, agent_kwargs in agent_configs:
        all_results[agent_name] = run_experiment(agent_class, agent_name, agent_kwargs)

    # --- Summary table ---
    # Reconstruction error checkpoints (0-indexed).
    ckpts = {'@25': 24, '@100': 99, '@200': 199}

    header_agent = f"{'Agent':<20}"
    header_stc   = f"{'Steps-to-Cov':>16}"
    header_rec   = "".join(f"  {'Recon'+k:>18}" for k in ckpts)
    sep = "=" * (20 + 16 + 20 * len(ckpts) + 2)

    print("\n" + sep)
    print(header_agent + header_stc + header_rec)
    print(sep)
    for name, res in all_results.items():
        stc      = res['steps_to_coverage_mean']
        stc_std  = res['steps_to_coverage_std']
        row = f"{name:<20}{stc:>9.1f} ±{stc_std:<5.1f}"
        for idx in ckpts.values():
            # Clamp index in case N_STEPS was reduced during a smoke test.
            i   = min(idx, len(res['reconstruction_error_mean']) - 1)
            val = res['reconstruction_error_mean'][i]
            std = res['reconstruction_error_std'][i]
            row += f"  {val:>8.4f} ±{std:.4f}"
        print(row)
    print(sep)

    return all_results


# ----------------------------------------------------------------------
# Manual verification — run: python3 experiment.py
# Uses a reduced config so the smoke test completes in seconds.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    # Temporarily override config for a fast smoke test.
    config.N_STEPS = 15
    config.N_SEEDS = 2

    print("Running smoke test (N_STEPS=15, N_SEEDS=2) ...")
    results = run_all_experiments()

    # Spot-check shapes and value ranges.
    for name, res in results.items():
        unc  = res['uncertainty_mean']
        cov  = res['coverage_mean']
        dist = res['distance_mean']
        rec  = res['reconstruction_error_mean']
        assert unc.shape  == (config.N_STEPS,), f"{name}: bad uncertainty shape"
        assert cov.shape  == (config.N_STEPS,), f"{name}: bad coverage shape"
        assert dist.shape == (config.N_STEPS,), f"{name}: bad distance shape"
        assert rec.shape  == (config.N_STEPS,), f"{name}: bad reconstruction shape"
        assert 0.0 <= cov[-1] <= 1.0,           f"{name}: coverage out of [0,1]"
        assert dist[-1] >= 0.0,                 f"{name}: negative distance"
        assert rec[-1]  >= 0.0,                 f"{name}: negative reconstruction error"
        print(f"  {name}: final_cov={cov[-1]:.3f}  final_unc={unc[-1]:.3f}"
              f"  dist={dist[-1]:.3f}  rec_err={rec[-1]:.4f}"
              f"  steps_to_cov={res['steps_to_coverage_mean']:.1f}")

    print("\nAll assertions passed.")

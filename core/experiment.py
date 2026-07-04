"""Full experiment runner: multi-seed episode loop, metric collection, and result serialization.

This branch (thesis/ivr-scheduler-comparison) is the IVR-only comparison experiment.
All seven scheduler conditions are evaluated on the same agent (IVR), same config,
and same seeds so results are directly comparable in a single figure/table.
"""

import os

import numpy as np
from tqdm import tqdm

import config
from core.metrics import compute_mae, compute_rmse, compute_nlpd
from core.environment import ScalarFieldEnvironment
from core.gp_factory import make_gp_model
import functools

from core.agents import IVRAgent
from core import cost_schedulers


def run_single_episode(agent_class, agent_kwargs, seed, width_range=None):
    """Run one active-learning episode and return per-step metrics.

    The episode proceeds for exactly ``config.N_STEPS`` steps.  At every step
    the agent picks the next grid point, moves to it, receives a noisy
    observation, and the GP belief is updated.  Reconstruction quality and
    calibration metrics are recorded after each GP update.

    Args:
        agent_class  (type):  Agent class to instantiate.
        agent_kwargs (dict):  Keyword arguments forwarded to the agent
                              constructor (must NOT include ``environment``
                              — it is created internally).
        seed         (int):   RNG seed controlling both the field layout and
                              the observation noise for this episode.
        width_range  (tuple): (min, max) for Gaussian widths in the field.
                              ``None`` uses the environment default (0.05, 0.15).

    Returns:
        dict: Contains the following keys:

            * ``'mae'``      – np.ndarray, shape (N_STEPS,): per-step MAE.
            * ``'rmse'``     – np.ndarray, shape (N_STEPS,): per-step RMSE.
            * ``'nlpd'``     – np.ndarray, shape (N_STEPS,): per-step NLPD.
            * ``'distance'`` – np.ndarray, shape (N_STEPS,): cumulative
              Euclidean path length after each step.
            * ``'final_mean_map'``        – np.ndarray, shape (G, G).
            * ``'final_uncertainty_map'`` – np.ndarray, shape (G, G).
            * ``'path'``   – np.ndarray, shape (N_STEPS + 1, 2).
            * ``'seed'``   – int: the seed used for this episode.
    """
    # --- Instantiate components ---
    env_kwargs = {} if width_range is None else {'width_range': width_range}
    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=seed,
        **env_kwargs,
    )
    gp    = make_gp_model()
    agent = agent_class(environment=env, **agent_kwargs)

    all_coords       = env.get_all_coords()        # (N, 2), fixed throughout the episode
    true_field_flat  = env.get_true_field().ravel() # (N,)  ground truth; never given to agent

    # --- Per-step metric buffers ---
    mae_curve      = np.zeros(config.N_STEPS)
    rmse_curve     = np.zeros(config.N_STEPS)
    nlpd_curve     = np.zeros(config.N_STEPS)
    distance_curve = np.zeros(config.N_STEPS)

    cumulative_dist = 0.0
    gp_snapshots    = {}             # keyed by 1-indexed step number

    # Steps at which to freeze a full GP state snapshot.
    _SNAPSHOT_STEPS = {25, 100, config.N_STEPS}

    for step in range(config.N_STEPS):
        prev_pos = agent.current_position.copy()  # snapshot before move

        # --- Decision and movement ---
        coord = agent.select_next(all_coords, gp)
        agent.move(coord)

        # --- Observation and belief update ---
        noisy_obs, _ = env.observe(coord)
        gp.update(coord, noisy_obs)

        # --- Metrics (computed after GP update so they reflect the new belief) ---
        mean, std = gp.predict(all_coords)

        mae_curve[step]      = compute_mae(mean, true_field_flat)
        rmse_curve[step]     = compute_rmse(mean, true_field_flat)
        nlpd_curve[step]     = compute_nlpd(mean, std, true_field_flat)
        cumulative_dist     += np.linalg.norm(coord - prev_pos)
        distance_curve[step] = cumulative_dist

        # Freeze a GP state snapshot at the designated steps (1-indexed).
        if (step + 1) in _SNAPSHOT_STEPS:
            gp_snapshots[step + 1] = {
                'mean_map':        gp.get_mean_map(all_coords, config.GRID_SIZE),
                'uncertainty_map': gp.get_uncertainty_map(all_coords, config.GRID_SIZE),
                'path':            agent.get_path().copy(),
            }

    return {
        'mae':                    mae_curve,
        'rmse':                   rmse_curve,
        'nlpd':                   nlpd_curve,
        'distance':               distance_curve,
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

            * ``'mae_mean'``  / ``'mae_std'``  – (N_STEPS,)
            * ``'rmse_mean'`` / ``'rmse_std'`` – (N_STEPS,)
            * ``'nlpd_mean'`` / ``'nlpd_std'`` – (N_STEPS,)
            * ``'distance_mean'`` / ``'distance_std'`` – (N_STEPS,)
            * ``'raw'`` – list of per-episode result dicts (length N_SEEDS)
    """
    raw_results = []
    for seed in tqdm(range(config.N_SEEDS), desc=f"{agent_name:<20}", unit="seed"):
        episode = run_single_episode(agent_class, agent_kwargs, seed)
        raw_results.append(episode)

    # Stack per-seed curves into (N_SEEDS, N_STEPS) matrices for easy aggregation.
    mae_arr  = np.array([r['mae']      for r in raw_results])
    rmse_arr = np.array([r['rmse']     for r in raw_results])
    nlpd_arr = np.array([r['nlpd']     for r in raw_results])
    dist_arr = np.array([r['distance'] for r in raw_results])

    # Persist raw episode data so figures can be regenerated without re-running.
    os.makedirs(config.DATA_DIR, exist_ok=True)
    save_path = os.path.join(config.DATA_DIR, f"{agent_name}_raw.npy")
    np.save(save_path, raw_results, allow_pickle=True)

    return {
        'mae_mean':      mae_arr.mean(axis=0),
        'mae_std':       mae_arr.std(axis=0),
        'rmse_mean':     rmse_arr.mean(axis=0),
        'rmse_std':      rmse_arr.std(axis=0),
        'nlpd_mean':     nlpd_arr.mean(axis=0),
        'nlpd_std':      nlpd_arr.std(axis=0),
        'distance_mean': dist_arr.mean(axis=0),
        'distance_std':  dist_arr.std(axis=0),
        'raw':           raw_results,
    }


def run_all_experiments():
    """IVR-only scheduler comparison experiment.

    Runs seven conditions — all using the IVR acquisition function with
    identical config and seeds — so results are directly comparable:

        Static λ=0.0   — no movement penalty (pure information seeking)
        Static λ=0.2   — weak penalty
        Static λ=0.5   — moderate penalty
        Static λ=1.0   — strong penalty
        BudgetDecay    — grows linearly 0 → 1.0 over the episode (time-based)
        EntropyAware   — rises as GP uncertainty resolves (GP-state-aware, novel)
        MarginalGain   — drops when last step was informative (GP-state-aware, novel)

    Returns:
        dict: Keyed by condition name; each value is the dict returned by
              ``run_experiment``.
    """
    shared_kwargs = {'grid_size': config.GRID_SIZE}

    # Build partial schedulers for each fixed static lambda value.
    def _static(lam):
        return functools.partial(cost_schedulers.static_lambda_scheduler, base_val=lam)

    agent_configs = [
        # --- Static λ sweep ---
        (IVRAgent, 'IVR_Static_0.0', {**shared_kwargs, 'lambda_scheduler': _static(0.0)}),
        (IVRAgent, 'IVR_Static_0.2', {**shared_kwargs, 'lambda_scheduler': _static(0.2)}),
        (IVRAgent, 'IVR_Static_0.5', {**shared_kwargs, 'lambda_scheduler': _static(0.5)}),
        (IVRAgent, 'IVR_Static_1.0', {**shared_kwargs, 'lambda_scheduler': _static(1.0)}),
        # --- Time-based baseline ---
        (IVRAgent, 'IVR_BudgetDecay',   {**shared_kwargs, 'lambda_scheduler': cost_schedulers.budget_decay_lambda_scheduler}),
        # --- GP-state-aware (novel) ---
        (IVRAgent, 'IVR_EntropyAware',  {**shared_kwargs, 'lambda_scheduler': cost_schedulers.entropy_aware_lambda_scheduler}),
        (IVRAgent, 'IVR_MarginalGain',  {**shared_kwargs, 'lambda_scheduler': cost_schedulers.marginal_gain_lambda_scheduler}),
    ]

    all_results = {}
    for agent_class, agent_name, agent_kwargs in agent_configs:
        all_results[agent_name] = run_experiment(agent_class, agent_name, agent_kwargs)

    # --- Summary table ---
    ckpts = {'@25': 24, '@100': 99, '@200': 199}

    header = f"{'Agent':<20} {'MAE@final':>10} {'RMSE@final':>11} {'NLPD@final':>11} {'Dist':>8}"
    sep = '=' * len(header)

    print('\n' + sep)
    print(header)
    print(sep)
    for name, res in all_results.items():
        last = min(config.N_STEPS - 1, len(res['mae_mean']) - 1)
        row = (
            f"{name:<20} "
            f"{res['mae_mean'][last]:>10.4f} "
            f"{res['rmse_mean'][last]:>11.4f} "
            f"{res['nlpd_mean'][last]:>11.4f} "
            f"{res['distance_mean'][last]:>8.2f}"
        )
        print(row)
    print(sep)

    return all_results


def run_ablation():
    """Run a four-condition ablation study comparing all agents.

    Each condition varies the observation budget and / or the field complexity.
    Config values are temporarily overridden and restored on exit.

    Returns:
        list[dict]: One entry per condition.
    """
    conditions = [
        {'label': 'Easy',          'n_steps': 200, 'n_gaussians': 8,  'width_range': (0.05, 0.15)},
        {'label': 'Harder budget', 'n_steps': 50,  'n_gaussians': 8,  'width_range': (0.05, 0.15)},
        {'label': 'Harder field',  'n_steps': 200, 'n_gaussians': 12, 'width_range': (0.02, 0.08)},
        {'label': 'Both hard',     'n_steps': 50,  'n_gaussians': 12, 'width_range': (0.02, 0.08)},
    ]

    agent_configs = [
        (MaxVarianceAgent, 'MaxVariance', {'grid_size': config.GRID_SIZE}),
        (ThompsonSamplingAgent, 'ThompsonSampling', {'grid_size': config.GRID_SIZE}),
        (GPUCBAgent, 'GP_UCB', {'grid_size': config.GRID_SIZE, 'kappa': 2.0}),
        (RandomAgent, 'Random', {'grid_size': config.GRID_SIZE}),
        (IVRAgent, 'IVR', {'grid_size': config.GRID_SIZE}),
    ]

    _orig_n_steps     = config.N_STEPS
    _orig_n_gaussians = config.N_GAUSSIANS

    ablation_results = []
    try:
        for cond in conditions:
            config.N_STEPS     = cond['n_steps']
            config.N_GAUSSIANS = cond['n_gaussians']

            cond_row = {'label': cond['label'], 'agents': {}}
            print(f"\n[Ablation] {cond['label']}  "
                  f"(N_STEPS={cond['n_steps']}, N_GAUSSIANS={cond['n_gaussians']}, "
                  f"widths={cond['width_range']})")

            for agent_class, agent_name, agent_kwargs in agent_configs:
                maes = []
                for seed in tqdm(range(config.N_SEEDS),
                                 desc=f"  {agent_name:<20}", leave=False):
                    ep = run_single_episode(
                        agent_class, agent_kwargs, seed,
                        width_range=cond['width_range'],
                    )
                    maes.append(float(ep['mae'][-1]))

                cond_row['agents'][agent_name] = {
                    'mean': float(np.mean(maes)),
                    'std':  float(np.std(maes)),
                }

            ablation_results.append(cond_row)
    finally:
        config.N_STEPS     = _orig_n_steps
        config.N_GAUSSIANS = _orig_n_gaussians

    # --- Summary table ---
    w = 108
    print('\n' + '=' * w)
    print(f"{'Condition':<18} | {'MaxVar':>14} | {'Thompson':>14} | {'GP-UCB':>14} | {'Random':>14} | {'IVR':>14}")
    print('=' * w)
    for row in ablation_results:
        parts = [f"{row['label']:<18}"]
        for aname in ['MaxVariance', 'ThompsonSampling', 'GP_UCB', 'Random', 'IVR']:
            a = row['agents'][aname]
            parts.append(f"{a['mean']:.4f} ±{a['std']:.4f}")
        print(' | '.join(parts))
    print('=' * w)

    return ablation_results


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
        mae  = res['mae_mean']
        rmse = res['rmse_mean']
        nlpd = res['nlpd_mean']
        dist = res['distance_mean']
        assert mae.shape  == (config.N_STEPS,), f"{name}: bad mae shape"
        assert rmse.shape == (config.N_STEPS,), f"{name}: bad rmse shape"
        assert nlpd.shape == (config.N_STEPS,), f"{name}: bad nlpd shape"
        assert dist.shape == (config.N_STEPS,), f"{name}: bad distance shape"
        assert dist[-1]   >= 0.0,               f"{name}: negative distance"
        assert mae[-1]    >= 0.0,               f"{name}: negative MAE"
        print(f"  {name}: MAE={mae[-1]:.4f}  RMSE={rmse[-1]:.4f}"
              f"  NLPD={nlpd[-1]:.4f}  dist={dist[-1]:.3f}")

    print("\nAll assertions passed.")

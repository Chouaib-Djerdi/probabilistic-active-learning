"""Publication-quality figure generation for experiment results and exploration analysis."""

import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import config

plt.style.use('seaborn-v0_8-whitegrid')

# Consistent colour and display-label mapping for all agents.
_COLORS = {
    'ThompsonSampling': '#1f77b4',   # muted blue
    'GP_UCB':           '#ff7f0e',   # muted orange
    'Random':           '#2ca02c',   # muted green
}
_LABELS = {
    'ThompsonSampling': 'Thompson Sampling',
    'GP_UCB':           'GP-UCB',
    'Random':           'Random',
}

# Shared imshow kwargs for every field/map panel.
_IMSHOW = dict(origin='lower', extent=[0, 1, 0, 1], aspect='auto')


# ======================================================================
# Individual plot functions
# ======================================================================

def plot_true_field(environment, save_path):
    """Save a heatmap of the environment's true scalar field.

    Args:
        environment (ScalarFieldEnvironment): Environment whose hidden field
            is retrieved via ``get_true_field()``.
        save_path   (str): File path for the saved figure.
    """
    field = environment.get_true_field()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(field, cmap='viridis', **_IMSHOW)
    fig.colorbar(im, ax=ax, label='Field value')
    ax.set_title('True Scalar Field', fontsize=13, fontweight='bold')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_gp_state(mean_map, uncertainty_map, agent_path, step, save_path):
    """Save a side-by-side view of the GP posterior mean and uncertainty.

    The agent's trajectory is overlaid as a white line on both panels, with
    the current position marked by a white circle so the viewer can relate
    the belief surfaces to the agent's exploration history.

    Args:
        mean_map        (np.ndarray): GP posterior mean, shape (G, G).
        uncertainty_map (np.ndarray): GP posterior std,  shape (G, G).
        agent_path      (np.ndarray): Visited coordinates, shape (n, 2).
        step            (int):        Current step number shown in titles.
        save_path       (str):        File path for the saved figure.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    panels = [
        (mean_map,        'viridis', 'Mean estimate',  f'GP Mean Estimate (Step {step})'),
        (uncertainty_map, 'plasma',  'Posterior std',  f'GP Uncertainty (Step {step})'),
    ]

    for ax, (data, cmap, cbar_label, title) in zip(axes, panels):
        im = ax.imshow(data, cmap=cmap, **_IMSHOW)
        fig.colorbar(im, ax=ax, label=cbar_label, shrink=0.92)

        # Trajectory line and current-position marker.
        if len(agent_path) > 1:
            ax.plot(agent_path[:, 0], agent_path[:, 1],
                    color='white', linewidth=1.5, alpha=0.85, zorder=3)
        ax.plot(agent_path[-1, 0], agent_path[-1, 1],
                'o', color='white', markersize=8,
                markeredgecolor='black', markeredgewidth=1, zorder=4)

        ax.set_title(title, fontsize=12, fontweight='bold')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_uncertainty_curves(results_dict, save_path):
    """Save a line plot of total uncertainty over time for all agents.

    The shaded band around each curve represents ± 1 standard deviation
    across seeds, giving a sense of run-to-run variability.

    Args:
        results_dict (dict): Keyed by agent name; each value must contain
            ``'uncertainty_mean'`` and ``'uncertainty_std'`` arrays of shape
            (N_STEPS,).
        save_path    (str):  File path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    steps = np.arange(1, config.N_STEPS + 1)

    for name, res in results_dict.items():
        color = _COLORS.get(name, '#333333')
        label = _LABELS.get(name, name)
        mean  = res['uncertainty_mean']
        std   = res['uncertainty_std']

        ax.plot(steps, mean, color=color, linewidth=2, label=label)
        ax.fill_between(steps, mean - std, mean + std,
                        color=color, alpha=0.15)

    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Total Uncertainty (Σ σ)', fontsize=12)
    ax.set_title('Uncertainty Reduction Over Time', fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.set_xlim(1, config.N_STEPS)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_coverage_curves(results_dict, save_path):
    """Save a line plot of map coverage over time for all agents.

    A horizontal dashed line marks ``config.COVERAGE_TARGET`` so the reader
    can quickly see when (or if) each agent reaches the goal.

    Args:
        results_dict (dict): Keyed by agent name; each value must contain
            ``'coverage_mean'`` and ``'coverage_std'`` arrays of shape
            (N_STEPS,).  Values are fractions in [0, 1] and are multiplied
            by 100 before plotting.
        save_path    (str):  File path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    steps = np.arange(1, config.N_STEPS + 1)

    for name, res in results_dict.items():
        color = _COLORS.get(name, '#333333')
        label = _LABELS.get(name, name)
        mean  = res['coverage_mean'] * 100   # fraction → percent
        std   = res['coverage_std']  * 100

        ax.plot(steps, mean, color=color, linewidth=2, label=label)
        ax.fill_between(steps, mean - std, mean + std,
                        color=color, alpha=0.15)

    # Target line.
    target_pct = config.COVERAGE_TARGET * 100
    ax.axhline(target_pct, color='dimgray', linestyle='--',
               linewidth=1.5, label=f'{target_pct:.0f}% target')

    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Map Coverage (%)', fontsize=12)
    ax.set_title('Coverage Over Time', fontsize=13, fontweight='bold')
    ax.set_xlim(1, config.N_STEPS)
    ax.set_ylim(0, 105)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_distance_comparison(results_dict, save_path):
    """Save a bar chart of mean total distance travelled per agent.

    Error bars show ± 1 standard deviation across seeds.

    Args:
        results_dict (dict): Keyed by agent name; each value must contain
            ``'distance_mean'`` and ``'distance_std'`` arrays of shape
            (N_STEPS,).  The final element of each is used.
        save_path    (str):  File path for the saved figure.
    """
    names  = list(results_dict.keys())
    means  = [results_dict[n]['distance_mean'][-1] for n in names]
    stds   = [results_dict[n]['distance_std'][-1]  for n in names]
    colors = [_COLORS.get(n, '#555555') for n in names]
    labels = [_LABELS.get(n, n) for n in names]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, color=colors, width=0.5, capsize=6,
           error_kw=dict(linewidth=1.5, ecolor='#333333'))
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Total Distance Travelled', fontsize=12)
    ax.set_title('Navigational Efficiency Comparison', fontsize=13, fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_steps_to_coverage(results_dict, save_path):
    """Save a bar chart of mean steps to reach ``config.COVERAGE_TARGET``.

    Error bars show ± 1 standard deviation across seeds.  If the target was
    never reached in an episode the value is capped at ``config.N_STEPS``,
    so bars touching the cap indicate incomplete coverage.

    Args:
        results_dict (dict): Keyed by agent name; each value must contain
            ``'steps_to_coverage_mean'`` and ``'steps_to_coverage_std'``
            scalars.
        save_path    (str):  File path for the saved figure.
    """
    names  = list(results_dict.keys())
    means  = [results_dict[n]['steps_to_coverage_mean'] for n in names]
    stds   = [results_dict[n]['steps_to_coverage_std']  for n in names]
    colors = [_COLORS.get(n, '#555555') for n in names]
    labels = [_LABELS.get(n, n) for n in names]

    fig, ax = plt.subplots(figsize=(7, 5))
    x = np.arange(len(names))
    ax.bar(x, means, yerr=stds, color=colors, width=0.5, capsize=6,
           error_kw=dict(linewidth=1.5, ecolor='#333333'))

    # Reference line at the budget ceiling.
    ax.axhline(config.N_STEPS, color='dimgray', linestyle='--',
               linewidth=1.2, label=f'Budget ({config.N_STEPS} steps)')

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel('Steps to 90% Coverage', fontsize=12)
    ax.set_title('Sample Efficiency Comparison', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_reconstruction_curves(results_dict, save_path):
    """Save the primary result figure: reconstruction error over time for all agents.

    Mean absolute error between the GP posterior mean and the true scalar field
    is plotted at every step, with ± 1 standard deviation shading across seeds.
    Lower is better; the curve shows how quickly each agent builds an accurate
    belief model of the environment.

    Args:
        results_dict (dict): Keyed by agent name; each value must contain
            ``'reconstruction_error_mean'`` and ``'reconstruction_error_std'``
            arrays of shape (N_STEPS,).
        save_path    (str):  File path for the saved figure.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    steps = np.arange(1, config.N_STEPS + 1)

    for name, res in results_dict.items():
        color = _COLORS.get(name, '#333333')
        label = _LABELS.get(name, name)
        mean  = res['reconstruction_error_mean']
        std   = res['reconstruction_error_std']

        ax.plot(steps, mean, color=color, linewidth=2, label=label)
        ax.fill_between(steps, mean - std, mean + std,
                        color=color, alpha=0.15)

    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('Mean Absolute Error', fontsize=12)
    ax.set_title('Reconstruction Error Over Time', fontsize=13, fontweight='bold')
    ax.set_xlim(1, config.N_STEPS)
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_exploration_sequence(episode_snapshots, save_path):
    """Save a four-panel figure showing how uncertainty is reduced over time.

    Each panel shows the GP uncertainty map at a specific step with the
    agent's path up to that point overlaid.  Together the panels illustrate
    how the agent progressively resolves the unknown field.

    Args:
        episode_snapshots (list[dict]): Exactly four dicts, each containing:

            * ``'uncertainty_map'`` (np.ndarray, shape (G, G))
            * ``'path'``            (np.ndarray, shape (n, 2)) — path up to
              this snapshot
            * ``'step'``            (int) — step number shown in panel title

        save_path (str): File path for the saved figure.
    """
    assert len(episode_snapshots) == 4, "exactly four snapshots required"

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))

    for ax, snap in zip(axes, episode_snapshots):
        im = ax.imshow(snap['uncertainty_map'], cmap='plasma', **_IMSHOW)
        fig.colorbar(im, ax=ax, label='Posterior std', shrink=0.88)

        path = snap['path']
        if len(path) > 1:
            ax.plot(path[:, 0], path[:, 1],
                    color='white', linewidth=1.5, alpha=0.85, zorder=3)
        ax.plot(path[-1, 0], path[-1, 1],
                'o', color='white', markersize=7,
                markeredgecolor='black', markeredgewidth=1, zorder=4)

        ax.set_title(f'Step {snap["step"]}', fontsize=11, fontweight='bold')
        ax.set_xlabel('x')
        ax.set_ylabel('y')

    fig.suptitle('Progressive Uncertainty Reduction', fontsize=14, fontweight='bold')
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ======================================================================
# Master figure generator
# ======================================================================

def generate_all_figures(results_dict, environment_sample):
    """Generate and save the complete figure suite for the experiment.

    Calls every plot function above with the appropriate data extracted from
    ``results_dict`` and ``environment_sample``, prints a confirmation line
    for each file saved.

    For the GP-state and exploration-sequence figures the first Thompson
    Sampling episode (seed 0) is used as the representative trajectory.
    Intermediate uncertainty maps are not stored during the experiment, so
    the final uncertainty map is used as the background for all exploration-
    sequence panels; the path is sliced to show the correct sub-trajectory.

    Args:
        results_dict       (dict): Return value of ``run_all_experiments()``.
        environment_sample:        Any object with a ``get_true_field()``
                                   method returning a (G, G) array.  Used
                                   only for the true-field figure.
    """
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    def _save(name, fn, *args):
        path = os.path.join(config.FIGURES_DIR, name)
        fn(*args, path)
        print(f"  Saved: {path}")

    # --- Static field ---
    _save('true_field.png', plot_true_field, environment_sample)

    # --- Learning curves ---
    _save('reconstruction_curves.png', plot_reconstruction_curves, results_dict)
    _save('uncertainty_curves.png',    plot_uncertainty_curves,    results_dict)
    _save('coverage_curves.png',       plot_coverage_curves,       results_dict)

    # --- Bar charts ---
    _save('distance_comparison.png', plot_distance_comparison, results_dict)

    # --- Episode-level figures from the first Thompson Sampling run ---
    ts_raw = results_dict.get('ThompsonSampling', {}).get('raw', [])
    if not ts_raw:
        print("  Skipping GP-state and exploration figures (no raw episodes found).")
        return

    ep   = ts_raw[0]
    path = ep['path']

    # GP-state progression snapshots at steps 25, 100, 200 (seed 0, Thompson Sampling).
    snapshots_by_step = ep.get('gp_snapshots', {})
    for step_num in (25, 100, 200):
        if step_num not in snapshots_by_step:
            print(f"  Skipping GP-state snapshot at step {step_num} (not stored in raw results).")
            continue
        snap = snapshots_by_step[step_num]
        _save(f'gp_state_step{step_num:03d}.png', plot_gp_state,
              snap['mean_map'], snap['uncertainty_map'],
              snap['path'], step_num)

    # Exploration sequence: slice path at 10 %, 25 %, 50 %, 100 % of budget.
    fractions = [0.10, 0.25, 0.50, 1.00]
    snapshots = [
        {
            'uncertainty_map': ep['final_uncertainty_map'],
            'path':            path[:max(2, int(config.N_STEPS * f)) + 1],
            'step':            max(1, int(config.N_STEPS * f)),
        }
        for f in fractions
    ]
    _save('exploration_sequence.png', plot_exploration_sequence, snapshots)


# ----------------------------------------------------------------------
# Manual verification — run: python3 plot.py
# Loads saved .npy results if present; falls back to synthetic data.
# ----------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    # --- Load real results or synthesise dummy data ---
    try:
        raw_results = {}
        for agent_name in ['ThompsonSampling', 'GP_UCB', 'Random']:
            raw = np.load(
                os.path.join(config.DATA_DIR, f'{agent_name}_raw.npy'),
                allow_pickle=True,
            )
            raw_results[agent_name] = {
                'uncertainty_mean': np.mean([r['uncertainty'] for r in raw], axis=0),
                'uncertainty_std':  np.std( [r['uncertainty'] for r in raw], axis=0),
                'coverage_mean':    np.mean([r['coverage']    for r in raw], axis=0),
                'coverage_std':     np.std( [r['coverage']    for r in raw], axis=0),
                'distance_mean':    np.mean([r['distance']    for r in raw], axis=0),
                'distance_std':     np.std( [r['distance']    for r in raw], axis=0),
                'steps_to_coverage_mean': float(np.mean([r['steps_to_coverage'] for r in raw])),
                'steps_to_coverage_std':  float(np.std( [r['steps_to_coverage'] for r in raw])),
                'raw': list(raw),
            }
        print("Loaded saved experiment results.")
    except FileNotFoundError:
        print("No saved results found — using synthetic data for verification.")
        N = config.N_STEPS
        rng = np.random.default_rng(0)
        raw_results = {}
        for i, agent_name in enumerate(['ThompsonSampling', 'GP_UCB', 'Random']):
            base = np.linspace(200, 50 + i * 15, N)
            raw_results[agent_name] = {
                'uncertainty_mean': base,
                'uncertainty_std':  np.ones(N) * 10,
                'coverage_mean':    np.clip(np.linspace(0.05, 0.85 - i * 0.05, N), 0, 1),
                'coverage_std':     np.ones(N) * 0.04,
                'distance_mean':    np.linspace(0, 12 - i, N),
                'distance_std':     np.ones(N) * 0.8,
                'steps_to_coverage_mean': float(120 + i * 15),
                'steps_to_coverage_std':  float(30.0),
                'raw': [],
            }

    # Minimal mock environment (only get_true_field is needed).
    class _MockEnv:
        def get_true_field(self_):
            rng = np.random.default_rng(config.RANDOM_STATE)
            return rng.uniform(0, 1, (config.GRID_SIZE, config.GRID_SIZE))

    print("Generating figures ...")
    generate_all_figures(raw_results, _MockEnv())
    print("Done.")

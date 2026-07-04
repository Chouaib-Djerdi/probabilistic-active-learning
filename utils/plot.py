"""Publication-quality figure generation for experiment results and exploration analysis."""

import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import config

plt.style.use('seaborn-v0_8-whitegrid')

# Consistent colour and display-label mapping for all conditions.
_COLORS = {
    # Static lambda sweep — blue family
    'IVR_Static_0.0': '#aec7e8',   # very light blue  (no penalty)
    'IVR_Static_0.2': '#6baed6',   # light blue
    'IVR_Static_0.5': '#2171b5',   # medium blue
    'IVR_Static_1.0': '#08306b',   # dark navy        (full penalty)
    # Time-based baseline — orange
    'IVR_BudgetDecay':  '#ff7f0e',
    # GP-state-aware novel schedulers — green family
    'IVR_EntropyAware': '#2ca02c',  # green
    'IVR_MarginalGain': '#98df8a',  # light green
    # Legacy entries kept for backward compatibility
    'MaxVariance_Static':      '#d62728',
    'MaxVariance_BudgetDecay': '#ff9896',
    'ThompsonSampling':        '#1f77b4',
    'GP_UCB':                  '#ff7f0e',
    'Random':                  '#2ca02c',
    'IVR_Static':              '#9467bd',
    'IVR_BudgetDecay_legacy':  '#c5b0d5',
}
_LABELS = {
    'IVR_Static_0.0': 'IVR  λ=0.0  (no penalty)',
    'IVR_Static_0.2': 'IVR  λ=0.2',
    'IVR_Static_0.5': 'IVR  λ=0.5',
    'IVR_Static_1.0': 'IVR  λ=1.0',
    'IVR_BudgetDecay':  'IVR  Budget Decay  (time-based)',
    'IVR_EntropyAware': 'IVR  Entropy-Aware  ★ novel',
    'IVR_MarginalGain': 'IVR  Marginal Gain  ★ novel',
    # Legacy
    'MaxVariance_Static':      'Max Var (Static)',
    'MaxVariance_BudgetDecay': 'Max Var (Decay)',
    'ThompsonSampling':        'Thompson Sampling',
    'GP_UCB':                  'GP-UCB',
    'Random':                  'Random',
    'IVR_Static':              'IVR (Static)',
    'IVR_BudgetDecay_legacy':  'IVR (Decay)',
}

_FALLBACK_COLORS = plt.rcParams['axes.prop_cycle'].by_key()['color']
_dynamic_color_idx = 0

def get_color(agent_name):
    """Retrieve a consistent color for an agent, dynamically assigning one if unknown."""
    global _dynamic_color_idx
    if agent_name in _COLORS:
        return _COLORS[agent_name]
    
    color = _FALLBACK_COLORS[_dynamic_color_idx % len(_FALLBACK_COLORS)]
    _COLORS[agent_name] = color  # Cache it so it stays consistent
    _dynamic_color_idx += 1
    return color

def get_label(agent_name):
    """Retrieve a clean display label for an agent, autogenerating one if unknown."""
    if agent_name in _LABELS:
        return _LABELS[agent_name]
    return agent_name.replace('_', ' ')

# Shared imshow kwargs for every field/map panel.
_IMSHOW = dict(origin='lower', extent=[0, 1, 0, 1], aspect='auto')


# ======================================================================
# Individual plot functions
# ======================================================================

def plot_true_field(environment, save_path):
    """Save a heatmap of the environment's true scalar field."""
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
    """Save a side-by-side view of the GP posterior mean and uncertainty."""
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


def _plot_metric_curve(results_dict, metric_mean_key, metric_std_key, ylabel, title, save_path, invert_y=False):
    """Generic function to plot learning curves with std deviation bands."""
    fig, ax = plt.subplots(figsize=(9, 5))
    steps = np.arange(1, config.N_STEPS + 1)

    for name, res in results_dict.items():
        color = get_color(name)
        label = get_label(name)
        
        # We might be loading data that used a smaller N_STEPS for smoke tests
        # We need to slice the steps or pad the mean to ensure they match
        mean  = res[metric_mean_key]
        std   = res[metric_std_key]
        n_points = min(len(steps), len(mean))

        ax.plot(steps[:n_points], mean[:n_points], color=color, linewidth=2, label=label)
        ax.fill_between(steps[:n_points], (mean - std)[:n_points], (mean + std)[:n_points],
                        color=color, alpha=0.15)

    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel(ylabel, fontsize=12)
    ax.set_title(title, fontsize=13, fontweight='bold')
    
    # Adjust xlim dynamically based on data
    ax.set_xlim(1, len(steps))
    if invert_y:
        ax.invert_yaxis()
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)

def plot_mae_curves(results_dict, save_path):
    _plot_metric_curve(results_dict, 'mae_mean', 'mae_std', 'Mean Absolute Error', 'Reconstruction Error (MAE) Over Time', save_path)

def plot_rmse_curves(results_dict, save_path):
    _plot_metric_curve(results_dict, 'rmse_mean', 'rmse_std', 'Root Mean Squared Error', 'Reconstruction Error (RMSE) Over Time', save_path)

def plot_nlpd_curves(results_dict, save_path):
    _plot_metric_curve(results_dict, 'nlpd_mean', 'nlpd_std', 'Negative Log Predictive Density', 'Model Calibration (NLPD) Over Time\n(Lower is better)', save_path)


def plot_distance_comparison(results_dict, save_path):
    """Save a bar chart of mean total distance travelled per agent."""
    names  = list(results_dict.keys())
    means  = [results_dict[n]['distance_mean'][-1] for n in names]
    stds   = [results_dict[n]['distance_std'][-1]  for n in names]
    colors = [get_color(n) for n in names]
    labels = [get_label(n) for n in names]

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


def plot_exploration_sequence(episode_snapshots, save_path):
    """Save a four-panel figure showing how uncertainty is reduced over time."""
    if len(episode_snapshots) != 4:
        print(f"Skipping exploration sequence: expected 4 snapshots, got {len(episode_snapshots)}")
        return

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


def plot_ablation(ablation_results, save_path):
    """Save a grouped bar chart summarising the ablation study."""
    if not ablation_results:
        return
        
    agent_names = list(ablation_results[0]['agents'].keys())
    n_groups    = len(ablation_results)
    
    # Dynamically calculate bar width and offsets based on number of agents
    n_agents = len(agent_names)
    bar_w    = 0.8 / n_agents if n_agents > 0 else 0.18
    offsets  = np.linspace(-0.4 + bar_w/2, 0.4 - bar_w/2, n_agents) if n_agents > 0 else []

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(n_groups)

    for agent_name, offset in zip(agent_names, offsets):
        means  = [r['agents'][agent_name]['mean'] for r in ablation_results]
        stds   = [r['agents'][agent_name]['std']  for r in ablation_results]
        color  = get_color(agent_name)
        label  = get_label(agent_name)
        ax.bar(x + offset, means, bar_w, yerr=stds, color=color, label=label,
               capsize=4, error_kw=dict(linewidth=1.2, ecolor='#333333'))

    ax.set_xticks(x)
    ax.set_xticklabels([r['label'] for r in ablation_results], fontsize=11)
    ax.set_ylabel('Final Reconstruction Error (MAE)', fontsize=12)
    ax.set_title('Ablation Study: Performance Across Conditions',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_scheduler_comparison(results_dict, save_path):
    """Unified 3-panel figure comparing all IVR scheduler conditions.

    Panels (left to right):
        1. MAE over time  — reconstruction quality (lower is better)
        2. NLPD over time — calibration quality   (lower is better)
        3. Total distance — navigational efficiency bar chart

    All conditions share the same x-axis range and color scheme so the
    figure can be dropped directly into the thesis.
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    steps = np.arange(1, config.N_STEPS + 1)

    # Ordered for the legend: static sweep first, then baselines, then novel.
    order = [
        'IVR_Static_0.0', 'IVR_Static_0.2', 'IVR_Static_0.5', 'IVR_Static_1.0',
        'IVR_BudgetDecay',
        'IVR_EntropyAware', 'IVR_MarginalGain',
    ]
    # Only keep conditions that actually exist in results_dict.
    present = [k for k in order if k in results_dict]

    # ---- Panel 1: MAE curves ----
    ax = axes[0]
    for name in present:
        res = results_dict[name]
        mean, std = res['mae_mean'], res['mae_std']
        n = min(len(steps), len(mean))
        lw = 2.5 if 'Entropy' in name or 'Marginal' in name else 1.5
        ls = '-'  if 'Entropy' in name or 'Marginal' in name else '--'
        ax.plot(steps[:n], mean[:n], color=get_color(name), label=get_label(name),
                linewidth=lw, linestyle=ls)
        ax.fill_between(steps[:n], (mean - std)[:n], (mean + std)[:n],
                        color=get_color(name), alpha=0.10)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('MAE', fontsize=12)
    ax.set_title('Reconstruction Quality (MAE)', fontsize=13, fontweight='bold')
    ax.set_xlim(1, config.N_STEPS)

    # ---- Panel 2: NLPD curves ----
    ax = axes[1]
    for name in present:
        res = results_dict[name]
        mean, std = res['nlpd_mean'], res['nlpd_std']
        n = min(len(steps), len(mean))
        lw = 2.5 if 'Entropy' in name or 'Marginal' in name else 1.5
        ls = '-'  if 'Entropy' in name or 'Marginal' in name else '--'
        ax.plot(steps[:n], mean[:n], color=get_color(name), label=get_label(name),
                linewidth=lw, linestyle=ls)
        ax.fill_between(steps[:n], (mean - std)[:n], (mean + std)[:n],
                        color=get_color(name), alpha=0.10)
    ax.set_xlabel('Step', fontsize=12)
    ax.set_ylabel('NLPD', fontsize=12)
    ax.set_title('Calibration Quality (NLPD)', fontsize=13, fontweight='bold')
    ax.set_xlim(1, config.N_STEPS)

    # ---- Panel 3: Distance bar chart ----
    ax = axes[2]
    x = np.arange(len(present))
    bar_colors = [get_color(n) for n in present]
    bar_labels  = [get_label(n) for n in present]
    means = [results_dict[n]['distance_mean'][-1] for n in present]
    stds  = [results_dict[n]['distance_std'][-1]  for n in present]
    bars = ax.bar(x, means, color=bar_colors, width=0.55,
                  yerr=stds, capsize=5,
                  error_kw=dict(linewidth=1.5, ecolor='#333333'))
    ax.set_xticks(x)
    ax.set_xticklabels(bar_labels, fontsize=9, rotation=30, ha='right')
    ax.set_ylabel('Total Distance Travelled', fontsize=12)
    ax.set_title('Navigational Efficiency', fontsize=13, fontweight='bold')

    # Single shared legend below all panels.
    handles = [
        plt.Line2D([0], [0], color=get_color(n), linewidth=2,
                   linestyle='-' if 'Entropy' in n or 'Marginal' in n else '--',
                   label=get_label(n))
        for n in present
    ]
    fig.legend(handles=handles, loc='lower center', ncol=4,
               fontsize=10, bbox_to_anchor=(0.5, -0.12))

    fig.suptitle(
        'IVR Agent — Cost Scheduler Comparison\n'
        f'(N_STEPS={config.N_STEPS}, N_SEEDS={config.N_SEEDS}, '
        f'Grid={config.GRID_SIZE}\u00d7{config.GRID_SIZE})',
        fontsize=14, fontweight='bold', y=1.02,
    )
    fig.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close(fig)


# ======================================================================
# Master figure generator
# ======================================================================

def generate_all_figures(results_dict, environment_sample):
    """Generate and save the complete figure suite for the experiment."""
    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    def _save(name, fn, *args):
        path = os.path.join(config.FIGURES_DIR, name)
        fn(*args, path)
        print(f"  Saved: {path}")

    # --- Static field ---
    _save('true_field.png', plot_true_field, environment_sample)

    # --- Learning curves ---
    _save('mae_curves.png',  plot_mae_curves,  results_dict)
    _save('rmse_curves.png', plot_rmse_curves, results_dict)
    _save('nlpd_curves.png', plot_nlpd_curves, results_dict)

    # --- Bar charts ---
    _save('distance_comparison.png', plot_distance_comparison, results_dict)

    # --- Unified scheduler comparison (IVR branch) ---
    _save('scheduler_comparison.png', plot_scheduler_comparison, results_dict)

    # --- Episode-level figures from the first available agent run ---
    agent_names = list(results_dict.keys())
    first_agent = agent_names[0] if agent_names else None
    agent_raw = results_dict.get(first_agent, {}).get('raw', []) if first_agent else []
    if not agent_raw:
        print("  Skipping GP-state and exploration figures (no raw episodes found).")
        return

    ep   = agent_raw[0]
    path = ep['path']

    # GP-state progression snapshots at steps 25, 100, 200 (seed 0).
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
    # Note: If the test only had 15 steps, we should use fewer or clamp it correctly.
    # But this is just for visualisation, so calculating the fractions over the actual
    # steps in the episode is safer.
    actual_n_steps = len(ep['mae'])
    fractions = [0.10, 0.25, 0.50, 1.00]
    snapshots = [
        {
            'uncertainty_map': ep['final_uncertainty_map'],
            'path':            path[:max(2, int(actual_n_steps * f)) + 1],
            'step':            max(1, int(actual_n_steps * f)),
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
        data_files = [f for f in os.listdir(config.DATA_DIR) if f.endswith('_raw.npy')]
        agent_names = [f.replace('_raw.npy', '') for f in data_files]
        if not agent_names:
            raise FileNotFoundError("No raw data files found.")
            
        for agent_name in agent_names:
            raw = np.load(
                os.path.join(config.DATA_DIR, f'{agent_name}_raw.npy'),
                allow_pickle=True,
            )
            raw_results[agent_name] = {
                'mae_mean':       np.mean([r['mae']      for r in raw], axis=0),
                'mae_std':        np.std( [r['mae']      for r in raw], axis=0),
                'rmse_mean':      np.mean([r['rmse']     for r in raw], axis=0),
                'rmse_std':       np.std( [r['rmse']     for r in raw], axis=0),
                'nlpd_mean':      np.mean([r['nlpd']     for r in raw], axis=0),
                'nlpd_std':       np.std( [r['nlpd']     for r in raw], axis=0),
                'distance_mean':  np.mean([r['distance'] for r in raw], axis=0),
                'distance_std':   np.std( [r['distance'] for r in raw], axis=0),
                'raw': list(raw),
            }
        print("Loaded saved experiment results.")
    except FileNotFoundError:
        print("No saved results found — using synthetic data for verification.")
        N = config.N_STEPS
        rng = np.random.default_rng(0)
        raw_results = {}
        for i, agent_name in enumerate(['AgentA', 'AgentB', 'AgentC']):
            base = np.linspace(1.5, 0.2 + i * 0.1, N)
            raw_results[agent_name] = {
                'mae_mean':       base,
                'mae_std':        np.ones(N) * 0.05,
                'rmse_mean':      base * 1.2,
                'rmse_std':       np.ones(N) * 0.06,
                'nlpd_mean':      np.linspace(2.0, -0.5 + i * 0.2, N),
                'nlpd_std':       np.ones(N) * 0.1,
                'distance_mean':  np.linspace(0, 12 - i, N),
                'distance_std':   np.ones(N) * 0.8,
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

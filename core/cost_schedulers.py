"""Movement cost schedulers for active learning agents.

A scheduler is a callable with the signature:

    scheduler(step, total_steps, gp_model) -> float

It returns λ_t — the movement penalty weight applied at step t.
The agent uses it inside the acquisition score as:

    adjusted_score(x) = normalised_acquisition(x) - λ_t * dist(x, x_current)

Four schedulers are provided:

    static_lambda_scheduler        — fixed λ throughout (baseline)
    budget_decay_lambda_scheduler  — grows linearly 0 → λ_max over the episode (baseline)
    entropy_aware_lambda_scheduler — rises as the GP learns the field (novel)
    marginal_gain_lambda_scheduler — drops when a step was informative, rises otherwise (novel)
"""

import numpy as np
import config


def _get_all_coords():
    """Return all grid coordinates as a (N, 2) array."""
    axis = np.linspace(0, 1, config.GRID_SIZE)
    xx, yy = np.meshgrid(axis, axis)
    return np.column_stack([xx.ravel(), yy.ravel()])


# ---------------------------------------------------------------------------
# Baseline schedulers
# ---------------------------------------------------------------------------

def static_lambda_scheduler(step, total_steps, gp_model, base_val=None):
    """Returns the same λ at every step.

    Args:
        step        (int):   Current step index (0-indexed).
        total_steps (int):   Total episode length.
        gp_model:            Current GP belief (unused).
        base_val    (float): Fixed λ value. Defaults to config.LAMBDA_COST.

    Returns:
        float: λ_t = base_val, constant throughout the episode.
    """
    if base_val is None:
        base_val = getattr(config, 'LAMBDA_COST', 0.5)
    return base_val


def budget_decay_lambda_scheduler(step, total_steps, gp_model, lambda_max=None):
    """Grows λ linearly from 0 to λ_max over the episode.

    The agent is free to explore anywhere early on, and increasingly
    penalised for long moves as the budget runs out.

    Args:
        step        (int):   Current step index (0-indexed).
        total_steps (int):   Total episode length.
        gp_model:            Current GP belief (unused).
        lambda_max  (float): λ at the final step. Defaults to config.LAMBDA_COST.

    Returns:
        float: λ_t = lambda_max * (t / T).
    """
    if lambda_max is None:
        lambda_max = getattr(config, 'LAMBDA_COST', 0.5)
    return lambda_max * (step / total_steps)


# ---------------------------------------------------------------------------
# Novel GP-aware schedulers
# ---------------------------------------------------------------------------

def entropy_aware_lambda_scheduler(step, total_steps, gp_model, lambda_max=None):
    """Raises λ as the GP learns the field, keeps it low while uncertainty is high.

    Measures how much of the initial posterior uncertainty has been resolved,
    and uses that fraction to scale λ. When the field is mostly unknown λ is
    near 0 (explore freely); as it is mapped, λ rises toward lambda_max
    (prefer nearby observations).

    Formula:
        λ_t = lambda_max * (1 - mean_std(t) / mean_std(prior))

    Args:
        step        (int):   Current step index (0-indexed).
        total_steps (int):   Total episode length.
        gp_model:            Current GP belief — queried at every call.
        lambda_max  (float): Maximum λ. Defaults to config.LAMBDA_COST.

    Returns:
        float: λ_t in [0, lambda_max].
    """
    if lambda_max is None:
        lambda_max = getattr(config, 'LAMBDA_COST', 0.5)

    if not gp_model.is_fitted:
        return 0.0

    _, std = gp_model.predict(_get_all_coords())
    sigma_t = float(np.mean(std))
    sigma_prior = 1.0  # GP prior std in standardised space

    information_resolved = float(np.clip(1.0 - sigma_t / sigma_prior, 0.0, 1.0))
    return lambda_max * information_resolved


def marginal_gain_lambda_scheduler(step, total_steps, gp_model,
                                    lambda_max=None, alpha=5.0):
    """Drops λ when the last step was informative; raises it when it was not.

    Tracks the drop in mean posterior std between consecutive steps. If the
    last observation produced a large uncertainty reduction, λ is suppressed
    so the agent can continue exploring freely. If it produced little gain,
    λ rises to discourage expensive travel for diminishing returns.

    Formula:
        gain(t) = (mean_std(t-1) - mean_std(t)) / mean_std(prior)
        λ_t = lambda_max * exp(-alpha * gain(t))

    Args:
        step        (int):   Current step index (0-indexed).
        total_steps (int):   Total episode length.
        gp_model:            Current GP belief — queried at every call.
        lambda_max  (float): Maximum λ (when gain ≈ 0). Defaults to config.LAMBDA_COST.
        alpha       (float): Sensitivity to the gain signal. Default 5.0.

    Returns:
        float: λ_t in [0, lambda_max].
    """
    if lambda_max is None:
        lambda_max = getattr(config, 'LAMBDA_COST', 0.5)

    if step == 0 or not gp_model.is_fitted:
        return 0.0

    _, std = gp_model.predict(_get_all_coords())
    sigma_t = float(np.mean(std))

    sigma_prev = getattr(gp_model, '_scheduler_sigma_prev', 1.0)
    gp_model._scheduler_sigma_prev = sigma_t

    delta_sigma = float(np.clip(sigma_prev - sigma_t, 0.0, None))
    normalised_gain = delta_sigma / 1.0  # normalise by prior std

    return lambda_max * float(np.exp(-alpha * normalised_gain))


# ---------------------------------------------------------------------------
# Verification — run: python -m core.cost_schedulers
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

    from core.environment import ScalarFieldEnvironment
    from core.gp_factory import make_gp_model

    print("=" * 60)
    print("Cost Scheduler Verification")
    print("=" * 60)

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )
    all_coords = env.get_all_coords()
    rng = np.random.default_rng(0)
    N_TEST = 30

    schedulers = [
        ("static",        static_lambda_scheduler),
        ("budget_decay",  budget_decay_lambda_scheduler),
        ("entropy_aware", entropy_aware_lambda_scheduler),
        ("marginal_gain", marginal_gain_lambda_scheduler),
    ]

    for name, scheduler in schedulers:
        gp = make_gp_model()
        print(f"\n[{name}]  λ at each step:")
        for step in range(N_TEST):
            coord = all_coords[rng.integers(len(all_coords))]
            noisy, _ = env.observe(coord)
            gp.update(coord, noisy)
            lam = scheduler(step, N_TEST, gp)
            bar = "█" * int(lam * 20)
            print(f"  step={step:>2d}  λ={lam:.4f}  {bar}")

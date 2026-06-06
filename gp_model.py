"""Gaussian Process belief model over the unknown scalar field."""

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF

import config


class GPModel:
    """A Gaussian Process that maintains a probabilistic belief over the scalar field.

    After each new observation the posterior is recomputed over all collected
    data, yielding an updated mean estimate and uncertainty surface that the
    decision policy can query.
    """

    def __init__(self):
        """Initialise the GP with an RBF kernel and empty observation buffers.

        The noise level is fixed via ``alpha`` rather than learned as a kernel
        hyperparameter, and optimizer restarts are disabled so that each call
        to ``update`` stays cheap even as the observation count grows.
        """
        # Bounds keep the optimizer from collapsing length_scale to near-zero, which would
        # prevent observations from propagating spatial information to neighbouring cells.
        kernel = RBF(length_scale=0.1, length_scale_bounds=(0.05, 0.5))

        self.gp = GaussianProcessRegressor(
            kernel=kernel,
            alpha=config.NOISE_STD ** 2,   # absorb known noise variance; avoids fitting it
            n_restarts_optimizer=0,         # skip hyperparameter optimisation for speed
            normalize_y=True,              # centre targets; improves numerical conditioning
        )

        self.observed_coords: list = []   # accumulates (2,) coord arrays
        self.observed_values: list = []   # accumulates scalar observations
        self.is_fitted: bool = False

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def update(self, coord, value):
        """Record a new observation and refit the GP on all data so far.

        scikit-learn's GaussianProcessRegressor computes the posterior
        analytically from the full Gram matrix, so there is no incremental
        update formula — we must refit from scratch each call.  This is
        acceptable here because the observation budget (N_STEPS) is small
        enough that the O(n³) Cholesky factorisation remains fast.

        Args:
            coord (np.ndarray): Observed grid coordinate, shape (2,).
            value (float):      Noisy scalar observation at ``coord``.
        """
        self.observed_coords.append(np.asarray(coord, dtype=float))
        self.observed_values.append(float(value))

        X = np.array(self.observed_coords)   # (n, 2) design matrix
        y = np.array(self.observed_values)   # (n,)  target vector

        self.gp.fit(X, y)
        self.is_fitted = True

    def predict(self, coords):
        """Return posterior mean and standard deviation at the given coordinates.

        Before any observation has been made the GP prior is used: mean zero
        and unit standard deviation (maximum uncertainty everywhere).

        Args:
            coords (np.ndarray): Query locations, shape (n_coords, 2).

        Returns:
            tuple:
                mean (np.ndarray): Posterior mean, shape (n_coords,).
                std  (np.ndarray): Posterior standard deviation, shape (n_coords,).
        """
        if not self.is_fitted:
            n = len(coords)
            return np.zeros(n), np.ones(n)  # uninformative prior: zero mean, max uncertainty

        mean, std = self.gp.predict(coords, return_std=True)
        return mean, std

    def sample_posterior(self, coords):
        """Draw one sample function from the GP posterior.

        A posterior sample is a plausible realisation of the hidden field
        given all observations collected so far.  Thompson Sampling selects
        the next query by maximising this sample, so each call must produce
        a fresh, independent draw — otherwise the policy would repeatedly
        visit the same point.

        Before the first observation the GP has no posterior to sample from,
        so a uniform random vector is returned as a stand-in for the flat
        uninformative prior.

        Args:
            coords (np.ndarray): Locations at which to evaluate the sample,
                                 shape (n_coords, 2).

        Returns:
            np.ndarray: One posterior sample evaluated at every coord,
                        shape (n_coords,).
        """
        if not self.is_fitted:
            # Flat prior — every location is equally plausible.
            return np.random.uniform(0.0, 1.0, size=len(coords))

        # Marginal posterior sample: mu + eps * sigma, eps ~ N(0,1) per location.
        # This avoids the O(N³) Cholesky factorisation that gp.sample_y requires
        # when sampling from the full joint posterior over N=grid_size² points.
        # For argmax-based selection the marginal approximation is sufficient:
        # uncertain locations still receive large random offsets, producing the
        # same implicit exploration bonus as a joint sample would.
        mean, std = self.gp.predict(coords, return_std=True)
        eps = np.random.standard_normal(len(coords))  # independent noise per location
        return mean + eps * std

    # ------------------------------------------------------------------
    # Map helpers (convenience wrappers for visualisation and metrics)
    # ------------------------------------------------------------------

    def get_uncertainty_map(self, all_coords, grid_size):
        """Return the posterior standard deviation reshaped onto the grid.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (grid_size², 2).
            grid_size  (int):        Number of cells per side.

        Returns:
            np.ndarray: Uncertainty surface, shape (grid_size, grid_size).
        """
        _, std = self.predict(all_coords)
        return std.reshape(grid_size, grid_size)

    def get_mean_map(self, all_coords, grid_size):
        """Return the posterior mean reshaped onto the grid.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (grid_size², 2).
            grid_size  (int):        Number of cells per side.

        Returns:
            np.ndarray: Mean surface, shape (grid_size, grid_size).
        """
        mean, _ = self.predict(all_coords)
        return mean.reshape(grid_size, grid_size)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_observations(self):
        """Number of observations recorded so far.

        Returns:
            int: Length of the observation history.
        """
        return len(self.observed_coords)


# ----------------------------------------------------------------------
# Manual verification — run: python3 gp_model.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt
    from environment import ScalarFieldEnvironment

    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )
    gp = GPModel()

    # Collect 10 random grid observations and feed them to the GP.
    rng = np.random.default_rng(0)
    all_coords = env.get_all_coords()
    chosen = all_coords[rng.choice(len(all_coords), size=10, replace=False)]

    print("Adding 10 observations:")
    for coord in chosen:
        noisy, true = env.observe(coord)
        gp.update(coord, noisy)
        print(f"  coord={coord.round(3)}  noisy={noisy:.4f}  n_obs={gp.n_observations}")

    # Predict over the full grid.
    mean_map = gp.get_mean_map(all_coords, config.GRID_SIZE)
    std_map  = gp.get_uncertainty_map(all_coords, config.GRID_SIZE)
    sample   = gp.sample_posterior(all_coords)

    print(f"\nPrediction range — mean: [{mean_map.min():.3f}, {mean_map.max():.3f}]"
          f"  std: [{std_map.min():.3f}, {std_map.max():.3f}]")
    print(f"Posterior sample range: [{sample.min():.3f}, {sample.max():.3f}]")

    # Side-by-side figure: mean (left) and uncertainty (right).
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    extent = [0, 1, 0, 1]

    im0 = axes[0].imshow(mean_map, origin="lower", extent=extent, cmap="viridis")
    fig.colorbar(im0, ax=axes[0], label="Predicted mean")
    axes[0].scatter(chosen[:, 0], chosen[:, 1], c="red", s=30, zorder=5, label="Observations")
    axes[0].set_title("GP posterior mean")
    axes[0].set_xlabel("x"); axes[0].set_ylabel("y")
    axes[0].legend()

    im1 = axes[1].imshow(std_map, origin="lower", extent=extent, cmap="plasma")
    fig.colorbar(im1, ax=axes[1], label="Posterior std")
    axes[1].scatter(chosen[:, 0], chosen[:, 1], c="red", s=30, zorder=5, label="Observations")
    axes[1].set_title("GP posterior uncertainty")
    axes[1].set_xlabel("x"); axes[1].set_ylabel("y")
    axes[1].legend()

    fig.tight_layout()
    out = os.path.join(config.FIGURES_DIR, "gp_test.png")
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out}")

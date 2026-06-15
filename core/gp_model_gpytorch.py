"""GPyTorch exact-GP belief model for global field reconstruction.

This is the project's sole GP backend.  It exposes the following interface
used by agents and the experiment runner:

    update(coord, value)            -> record an observation and refit
    predict(coords)                 -> (mean, std)
    sample_posterior(coords)        -> one marginal posterior draw
    get_mean_map(coords, grid)      -> mean reshaped onto the grid
    get_uncertainty_map(coords, g)  -> std  reshaped onto the grid
    n_observations (property)
    is_fitted      (attribute)

Design notes
------------
* The model is an exact GP (``gpytorch.models.ExactGP``): the posterior is
  computed analytically from the full kernel matrix.  There is no incremental
  update — every ``update`` rebuilds the GP on all data so far.  The small
  observation budget keeps the O(n³) solve cheap.
* Hyperparameters are *fixed* (RBF length-scale = ``config.GP_LENGTH_SCALE``,
  known observation noise) to keep each update deterministic and fast.
  Targets are z-scored before fitting (zero mean, unit std) and predictions
  are mapped back to the original scale.
* CUDA is used automatically when available, otherwise CPU.  At our data size
  the GPU may not be faster — kernel matrices are tiny and host<->device
  transfer dominates — so a non-speedup is expected, not a bug.  Per-update
  fit times are recorded and can be printed via ``config.GP_TIMING_VERBOSE``.
"""

import time

import numpy as np
import torch
import gpytorch

import config


# ----------------------------------------------------------------------
# Device resolution (cached so we only probe / announce once)
# ----------------------------------------------------------------------

_DEVICE = None


def resolve_device():
    """Return the torch device to use, preferring CUDA when available.

    The result is cached on first call so repeated construction of GP models
    (one per episode) does not re-probe the driver.

    Returns:
        torch.device: ``cuda`` if a CUDA GPU is visible, else ``cpu``.
    """
    global _DEVICE
    if _DEVICE is None:
        _DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return _DEVICE


def device_description():
    """Return a human-readable description of the active device.

    Returns:
        str: e.g. ``"cuda — NVIDIA GeForce RTX 4060 Laptop GPU"`` or ``"cpu"``.
    """
    device = resolve_device()
    if device.type == "cuda":
        return f"cuda - {torch.cuda.get_device_name(device)}"
    return "cpu"


# ----------------------------------------------------------------------
# Exact GP definition
# ----------------------------------------------------------------------

class _ExactGPModel(gpytorch.models.ExactGP):
    """Minimal exact GP: zero constant mean + plain RBF kernel.

    Uses a bare ``RBFKernel`` (no ``ScaleKernel`` wrapper) with unit output
    amplitude in the standardised target space.  Hyperparameters are set
    externally via ``config.GP_LENGTH_SCALE`` and left untrained.
    """

    def __init__(self, train_x, train_y, likelihood):
        super().__init__(train_x, train_y, likelihood)
        self.mean_module = gpytorch.means.ZeroMean()   # matches normalize_y=True prior
        self.covar_module = gpytorch.kernels.RBFKernel()  # no ScaleKernel — unit amplitude

    def forward(self, x):
        mean = self.mean_module(x)
        covar = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean, covar)


class GPModelGPyTorch:
    """GPyTorch-backed belief model for global field reconstruction."""

    # RBF length-scale read from the central config.
    # No _OUTPUT_SCALE: plain RBFKernel has unit amplitude in the
    # standardised (z-scored) target space.
    _LENGTH_SCALE = config.GP_LENGTH_SCALE

    def __init__(self):
        """Initialise empty observation buffers and resolve the device."""
        self.device = resolve_device()

        self.observed_coords: list = []   # accumulates (2,) coord arrays
        self.observed_values: list = []   # accumulates scalar observations
        self.is_fitted: bool = False

        # Built lazily in _rebuild() once data exists.
        self._model = None
        self._likelihood = None
        self._y_mean = 0.0   # target standardisation params (set on each refit)
        self._y_std = 1.0

        # Per-update fit timings in seconds (one entry per update() call).
        self.update_times: list = []

    # ------------------------------------------------------------------
    # Core interface
    # ------------------------------------------------------------------

    def update(self, coord, value):
        """Record a new observation and refit the exact GP on all data so far.

        Args:
            coord (np.ndarray): Observed grid coordinate, shape (2,).
            value (float):      Noisy scalar observation at ``coord``.
        """
        start = time.perf_counter()

        self.observed_coords.append(np.asarray(coord, dtype=float))
        self.observed_values.append(float(value))
        self._rebuild()
        self.is_fitted = True

        # Ensure GPU work is finished before stopping the clock, otherwise the
        # asynchronous CUDA queue would make the timing meaningless.
        if self.device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start
        self.update_times.append(elapsed)

        if getattr(config, "GP_TIMING_VERBOSE", False):
            print(f"[GP fit] n={self.n_observations:<4d} "
                  f"time={elapsed * 1e3:7.2f} ms  device={self.device.type}")

    def _rebuild(self):
        """Reconstruct the GP, likelihood, and standardised training tensors.

        Target standardisation procedure:
          - Targets are z-scored (zero mean, unit std) before fitting.
          - The prior mean is fixed at 0 in the standardised space.
          - The RBF kernel has unit output-scale in the standardised space.
          - Observation noise is expressed in standardised units.
        """
        X = np.array(self.observed_coords)          # (n, 2)
        y = np.array(self.observed_values)          # (n,)

        # Standardise targets (analogue of scikit-learn's normalize_y=True).
        self._y_mean = float(y.mean())
        self._y_std = float(y.std()) if y.std() > 1e-9 else 1.0  # guard against zero variance
        y_norm = (y - self._y_mean) / self._y_std

        train_x = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        train_y = torch.as_tensor(y_norm, dtype=torch.float32, device=self.device)

        # Known observation noise, expressed in standardised target units.
        noise_var = (config.NOISE_STD / self._y_std) ** 2

        likelihood = gpytorch.likelihoods.GaussianLikelihood()
        model = _ExactGPModel(train_x, train_y, likelihood)

        # Fix hyperparameters — no gradient-based training:
        #   length_scale = config.GP_LENGTH_SCALE  (fixed RBF length-scale)
        #   mean         = 0.0   (ZeroMean in standardised space)
        #   noise        = (NOISE_STD / y_std)²  (expressed in std-units)
        model.covar_module.lengthscale = self._LENGTH_SCALE
        likelihood.noise = noise_var

        model.to(self.device)
        likelihood.to(self.device)
        model.eval()
        likelihood.eval()

        self._model = model
        self._likelihood = likelihood

    def _posterior(self, coords):
        """Return latent posterior (mean, std) tensors on CPU as numpy arrays.

        Uses the latent function posterior (not the observation likelihood) so
        that uncertainty shrinks toward zero in well-observed regions, which
        the reconstruction quality metrics (MAE, RMSE, NLPD) rely on.
        """
        test_x = torch.as_tensor(
            np.asarray(coords, dtype=float), dtype=torch.float32, device=self.device
        )
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            f = self._model(test_x)
            mean_norm = f.mean
            std_norm = f.variance.clamp_min(0.0).sqrt()

        # Map back to the original (un-standardised) target scale.
        mean = mean_norm.cpu().numpy() * self._y_std + self._y_mean
        std = std_norm.cpu().numpy() * self._y_std
        return mean, std

    def predict(self, coords):
        """Return posterior mean and standard deviation at the given coordinates.

        Before any observation the GP prior is used: mean zero and unit standard
        deviation (maximum uncertainty everywhere), matching ``GPModel``.

        Args:
            coords (np.ndarray): Query locations, shape (n_coords, 2).

        Returns:
            tuple: (mean, std), each shape (n_coords,).
        """
        if not self.is_fitted:
            n = len(coords)
            return np.zeros(n), np.ones(n)
        return self._posterior(coords)

    def get_posterior_covariance(self, coords):
        """Return the full joint posterior covariance matrix as a torch.Tensor.

        Args:
            coords (np.ndarray): Query locations, shape (N, 2).

        Returns:
            torch.Tensor: The (N, N) joint covariance matrix on the active device.
        """
        test_x = torch.as_tensor(
            np.asarray(coords, dtype=float), dtype=torch.float32, device=self.device
        )
        if not self.is_fitted:
            # Prior covariance: plain RBFKernel
            covar_module = gpytorch.kernels.RBFKernel().to(self.device)
            covar_module.lengthscale = self._LENGTH_SCALE
            with torch.no_grad():
                covar = covar_module(test_x).evaluate()
            return covar

        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            f = self._model(test_x)
            covar_norm = f.covariance_matrix

        # Map back to original target scale: Cov(y) = y_std^2 * Cov(y_norm)
        covar = covar_norm * (self._y_std ** 2)
        return covar

    def sample_posterior(self, coords):
        """Draw one marginal posterior sample at the given coordinates.

        Mirrors ``GPModel.sample_posterior``: a per-location draw ``mu + eps*sigma``
        rather than a joint sample.  For the argmax-based Thompson Sampling policy
        this marginal approximation gives the same implicit exploration bonus while
        avoiding an expensive joint Cholesky factorisation.

        Before the first observation a uniform random vector stands in for the flat
        prior.

        Args:
            coords (np.ndarray): Locations to evaluate, shape (n_coords, 2).

        Returns:
            np.ndarray: One posterior sample per location, shape (n_coords,).
        """
        if not self.is_fitted:
            return np.random.uniform(0.0, 1.0, size=len(coords))

        mean, std = self._posterior(coords)
        eps = np.random.standard_normal(len(coords))
        return mean + eps * std

    # ------------------------------------------------------------------
    # Map helpers (convenience wrappers for visualisation and metrics)
    # ------------------------------------------------------------------

    def get_uncertainty_map(self, all_coords, grid_size):
        """Return the posterior standard deviation reshaped onto the grid."""
        _, std = self.predict(all_coords)
        return std.reshape(grid_size, grid_size)

    def get_mean_map(self, all_coords, grid_size):
        """Return the posterior mean reshaped onto the grid."""
        mean, _ = self.predict(all_coords)
        return mean.reshape(grid_size, grid_size)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def n_observations(self):
        """Number of observations recorded so far."""
        return len(self.observed_coords)

    @property
    def mean_update_time(self):
        """Mean per-update fit time in seconds (0.0 if no updates yet)."""
        return float(np.mean(self.update_times)) if self.update_times else 0.0


# ----------------------------------------------------------------------
# Manual verification — run: python gp_model_gpytorch.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from core.environment import ScalarFieldEnvironment

    print(f"Device in use: {device_description()}")

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )
    gp = GPModelGPyTorch()

    rng = np.random.default_rng(0)
    all_coords = env.get_all_coords()
    chosen = all_coords[rng.choice(len(all_coords), size=10, replace=False)]

    print("\nAdding 10 observations (per-update fit timing):")
    for coord in chosen:
        noisy, _ = env.observe(coord)
        gp.update(coord, noisy)
        print(f"  n_obs={gp.n_observations:<3d} "
              f"fit={gp.update_times[-1] * 1e3:7.2f} ms")

    mean_map = gp.get_mean_map(all_coords, config.GRID_SIZE)
    std_map = gp.get_uncertainty_map(all_coords, config.GRID_SIZE)
    sample = gp.sample_posterior(all_coords)

    print(f"\nMean per-update fit time: {gp.mean_update_time * 1e3:.2f} ms")
    print(f"Prediction range — mean: [{mean_map.min():.3f}, {mean_map.max():.3f}]"
          f"  std: [{std_map.min():.3f}, {std_map.max():.3f}]")
    print(f"Posterior sample range: [{sample.min():.3f}, {sample.max():.3f}]")

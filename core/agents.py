"""Active learning agents for field reconstruction and Bayesian optimisation.

Reconstruction-focused:
    MaxVarianceAgent  — selects the point of maximum posterior uncertainty.

Legacy / Baselines:
    ThompsonSamplingAgent — posterior-sample argmax (BO).
    GPUCBAgent            — upper-confidence-bound (BO).
    RandomAgent           — uniform random (lower-bound baseline).
"""

from abc import ABC, abstractmethod

import numpy as np
import torch

import config
from core import cost_schedulers


# ======================================================================
# Base class
# ======================================================================

class BaseAgent(ABC):
    """Abstract base for all active learning agents.

    Every agent maintains a current position on the grid, a history of
    visited coordinates (the path), and a step counter.  Subclasses must
    implement ``select_next`` to provide their specific acquisition strategy.
    """

    def __init__(self, environment, grid_size, lambda_scheduler=cost_schedulers.static_lambda_scheduler):
        """Initialise shared agent state.

        The agent starts at the grid point closest to the centre of the unit
        square so that no agent has a positional advantage at the first step.

        Args:
            environment  (ScalarFieldEnvironment): The 2D environment to explore.
            grid_size    (int):   Number of grid cells per side.
            lambda_cost  (float): Weight applied to the movement cost term.
        """
        self.environment = environment
        self.grid_size   = grid_size
        self.lambda_scheduler = lambda_scheduler

        # Centre of linspace(0,1,grid_size) — the exact middle lattice point.
        centre_val = np.linspace(0, 1, grid_size)[grid_size // 2]
        self.current_position = np.array([centre_val, centre_val])

        self.path       = [self.current_position.copy()]  # history of visited coords
        self.step_count = 0

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def select_next(self, all_coords, gp_model):
        """Choose the next coordinate to observe.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModel):    Current GP belief over the field.

        Returns:
            np.ndarray: Selected grid coordinate, shape (2,).

        Raises:
            NotImplementedError: If the subclass does not implement this method.
        """
        raise NotImplementedError(
            f"{type(self).__name__} must implement select_next()"
        )

    # ------------------------------------------------------------------
    # Shared mechanics
    # ------------------------------------------------------------------

    def move(self, coord):
        """Move the agent to ``coord`` and record the step.

        Args:
            coord (np.ndarray): Destination grid coordinate, shape (2,).
        """
        self.current_position = np.asarray(coord, dtype=float)
        self.path.append(self.current_position.copy())
        self.step_count += 1

    def _apply_movement_cost(self, scores, candidate_coords, gp_model):
        lambda_t = self.lambda_scheduler(self.step_count, config.N_STEPS, gp_model)

        # 1. Isolate only valid, finite utility scores (ignore -inf masks)
        finite_mask = np.isfinite(scores)
        
        # Fallback safety check if an episode is completely exhausted
        if not np.any(finite_mask):
            return scores
            
        # 2. Create a clean array copy to preserve original masking
        norm_scores = np.array(scores, dtype=np.float64)
        
        # 3. Compute min-max limits strictly over unvisited, finite space
        min_s = np.min(scores[finite_mask])
        max_s = np.max(scores[finite_mask])
        score_range = max_s - min_s
        
        if score_range > 1e-8:
            norm_scores[finite_mask] = (scores[finite_mask] - min_s) / score_range
        else:
            norm_scores[finite_mask] = 0.0  # Safe fallback if all unvisited choices are uniform
            
        # 4. Calculate spatial Euclidean distance vectors
        distances = np.linalg.norm(candidate_coords - self.current_position, axis=1)
        
        # 5. Subtract the regularized cost (masked values remain -inf and are ignored)
        return norm_scores - (lambda_t * distances)

    def get_path(self):
        """Return the full trajectory as a 2-D array.

        Args:
            None

        Returns:
            np.ndarray: Visited coordinates in order, shape (n_steps + 1, 2).
                        The first row is the starting position.
        """
        return np.array(self.path)


# ======================================================================
# Thompson Sampling agent
# ======================================================================

class ThompsonSamplingAgent(BaseAgent):
    """Active learning agent that selects observations via Thompson Sampling.

    At each step a single function is drawn from the GP posterior and the
    agent moves to the highest-scoring candidate under that sample
    (after applying the movement cost penalty).
    """

    def select_next(self, all_coords, gp_model):
        """Select the next observation point using Thompson Sampling.

        Sampling a full function from the posterior rather than greedily
        taking the argmax of the mean produces better exploration: the mean
        is overconfident in already-visited regions, so the argmax would keep
        returning the same high-mean point.  A posterior sample, by contrast,
        assigns random but plausible values across the *entire* domain,
        naturally directing the agent toward uncertain regions without explicit
        uncertainty bonuses — the exploration-exploitation tradeoff is handled
        implicitly through posterior variance.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModel):    Current GP belief over the field.

        Returns:
            np.ndarray: Selected grid coordinate, shape (2,).
        """
        sample   = gp_model.sample_posterior(all_coords)    # one draw from posterior
        adjusted = self._apply_movement_cost(sample, all_coords, gp_model)
        return all_coords[np.argmax(adjusted)]


# ======================================================================
# Random agent
# ======================================================================

class RandomAgent(BaseAgent):
    """Baseline agent that selects observation points uniformly at random.

    This agent ignores the GP model entirely and applies no movement cost.
    It represents a memoryless agent with no planning horizon: it has no
    notion of what has already been observed or how far a candidate is from
    its current position.  Its performance is the expected lower bound that
    any principled active learning method should exceed.
    """

    def select_next(self, all_coords, gp_model):
        """Return a uniformly random grid coordinate.

        The ``gp_model`` argument is accepted for interface compatibility but
        is never used: the random agent makes no use of the accumulated belief.
        No movement cost is applied because a memoryless agent has no notion
        of a planned trajectory to penalise departures from.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModel):    Ignored.

        Returns:
            np.ndarray: A uniformly sampled grid coordinate, shape (2,).
        """
        idx = np.random.randint(len(all_coords))  # uniform over all grid points
        return all_coords[idx]


# ======================================================================
# MaxVariance agent (global field reconstruction)
# ======================================================================

class MaxVarianceAgent(BaseAgent):
    """Reconstruction agent that greedily reduces global posterior uncertainty.

    At each step the agent moves to the grid point with the highest posterior
    standard deviation (after subtracting a distance penalty).  This is the
    simplest pure-exploration acquisition function: it directs observations
    toward the most uncertain region of the field, which provably minimises
    the integrated posterior variance under certain kernel regularity
    conditions (Srinivas et al., 2010; Krause et al., 2008).

    Unlike Thompson Sampling or GP-UCB, MaxVariance ignores the posterior
    mean entirely — it has no notion of "exploitation".  This makes it the
    ideal baseline for the field-reconstruction objective where the goal is
    uniform uncertainty reduction rather than peak-finding.
    """

    def select_next(self, all_coords, gp_model):
        """Select the coordinate with the highest penalised posterior std.

        Acquisition score per candidate:
            score(x) = σ(x) − λ · ‖x − x_current‖

        where σ(x) is the GP posterior standard deviation and λ is the
        movement cost weight from ``config.LAMBDA_COST``.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModel):    Current GP belief over the field.

        Returns:
            np.ndarray: Selected grid coordinate, shape (2,).
        """
        _, std = gp_model.predict(all_coords)
        adjusted = self._apply_movement_cost(std, all_coords, gp_model)
        return all_coords[np.argmax(adjusted)]


# ======================================================================
# GP-UCB agent
# ======================================================================

class GPUCBAgent(BaseAgent):
    """Active learning agent that selects observations via the GP-UCB rule.

    GP-UCB (Srinivas et al., 2010) is a theoretically grounded acquisition
    function with sublinear cumulative regret bounds.  It provides a
    deterministic but principled baseline against which Thompson Sampling
    can be compared.
    """

    def __init__(self, environment, grid_size, lambda_scheduler=cost_schedulers.static_lambda_scheduler, kappa=2.0):
        """Initialise the GP-UCB agent.

        Args:
            environment  (ScalarFieldEnvironment): The 2D environment to explore.
            grid_size    (int):   Number of grid cells per side.
            lambda_scheduler (callable): Dynamic cost scheduler.
            kappa        (float): Exploration parameter.  Higher values favour
                                  high-uncertainty regions; lower values exploit
                                  the current mean estimate more aggressively.
                                  Defaults to 2.0, a common practical choice.
        """
        super().__init__(environment, grid_size, lambda_scheduler)
        self.kappa = kappa

    def select_next(self, all_coords, gp_model):
        """Select the next observation point using the GP-UCB acquisition function.

        UCB score = mu(x) + kappa * sigma(x).  The mean term exploits the
        current best estimate of the field, while the standard-deviation term
        explores regions where the belief is uncertain.  ``kappa`` trades off
        between the two: theoretically, scheduling kappa to grow as O(sqrt(t))
        achieves no-regret, but in practice a fixed moderate value (2.0) works
        well across many benchmarks.

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModel):    Current GP belief over the field.

        Returns:
            np.ndarray: Selected grid coordinate, shape (2,).
        """
        mean, std = gp_model.predict(all_coords)
        ucb      = mean + self.kappa * std  # upper confidence bound per candidate
        adjusted = self._apply_movement_cost(ucb, all_coords, gp_model)
        return all_coords[np.argmax(adjusted)]


# ======================================================================
# Informative Vector Routing (IVR) agent
# ======================================================================

class IVRAgent(BaseAgent):
    """Information-theoretic look-ahead agent for global reconstruction.

    Evaluates the conditional variance reduction across the entire grid for
    every candidate observation point simultaneously. Selects the candidate
    that maximally reduces the total posterior variance using vectorized
    PyTorch operations.
    """

    def select_next(self, all_coords, gp_model):
        """Select the coordinate that maximises global variance reduction.

        Variance reduction from observing x on target x' is:
            K(x', x)^2 / (K(x, x) + noise_std^2)

        Args:
            all_coords (np.ndarray): All grid coordinates, shape (N, 2).
            gp_model   (GPModelGPyTorch): Current GP belief over the field.

        Returns:
            np.ndarray: Selected grid coordinate, shape (2,).
        """
        # Fetch the full (N, N) posterior covariance matrix
        K = gp_model.get_posterior_covariance(all_coords)

        # Compute variance reductions simultaneously using PyTorch vectorization
        diag_K = torch.diagonal(K)
        noise_var = config.NOISE_STD ** 2

        # Sum of K^2 over columns (dim=0), divided by diagonal + noise
        variance_gains = torch.sum(K ** 2, dim=0) / (diag_K + noise_var)

        # Apply unvisited coordinate boolean masks
        visited_set = {tuple(p) for p in self.path}
        unvisited_mask = torch.tensor(
            [tuple(c) not in visited_set for c in all_coords],
            dtype=torch.bool,
            device=K.device
        )
        
        # Penalise visited points heavily
        variance_gains[~unvisited_mask] = float('-inf')

        # Convert back to numpy for legacy movement cost function
        gains_np = variance_gains.cpu().numpy()

        # Apply movement costs
        adjusted_scores = self._apply_movement_cost(gains_np, all_coords, gp_model)

        return all_coords[np.argmax(adjusted_scores)]


# ======================================================================
# Mutual Information (MI) agent
# ======================================================================

class MutualInformationAgent(BaseAgent):
    """Information-theoretic agent maximizing True Shannon Mutual Information.

    Selects observations based on the strict Krause et al. (2008) formulation:
        Score_MI(x) = log(sigma_t^2(x) + noise_var) - log(sigma_local^2(x) + noise_var)
    
    where sigma_local^2(x) = 1 / [K_prior^-1]_xx represents the uncertainty left 
    at x if all other locations in the environment were perfectly known. This 
    forces global information optimization and mitigates boundary traps.
    """

    def __init__(self, environment, grid_size, lambda_scheduler=None):
        super().__init__(environment, grid_size, lambda_scheduler)
        # Cached local variance vector (computed once at the very first step)
        self.sigma_local_sq = None

    def select_next(self, all_coords, gp_model):
        """Select the coordinate that maximizes global Mutual Information."""
        
        # 1. Fetch current posterior covariance and force dense PyTorch tensor evaluation
        K_post_lazy = gp_model.get_posterior_covariance(all_coords)
        K_post = K_post_lazy.to_dense()  # Unpacks GPyTorch LazyTensor securely
        
        # Extract current posterior variance at each coordinate: sigma_t^2(x)
        sigma_t_sq = torch.diagonal(K_post)
        noise_var = config.NOISE_STD ** 2

        # 2. Compute the static Krause local geometric penalty ONCE at step 0
        if self.sigma_local_sq is None:
            # The GP wrapper returns the prior covariance before any observation,
            # so we can use the public API without reaching into private fields.
            K_prior = gp_model.get_posterior_covariance(all_coords)
            
            # Add a small identity jitter matrix along the diagonal for matrix inversion stability
            jitter = 1e-6 * torch.eye(K_prior.size(0), device=K_prior.device)
            K_prior_inv = torch.inverse(K_prior + jitter)
            
            # Conditional variance shortcut: 1 / diag(K_prior^-1)
            self.sigma_local_sq = 1.0 / torch.diagonal(K_prior_inv)

        # 3. Compute True Shannon Mutual Information (Log Scale Variance Ratios)
        mi_scores = torch.log(sigma_t_sq + noise_var) - torch.log(self.sigma_local_sq + noise_var)

        # 4. Bulletproof Index-Masking: Avoid float hashing issues by using distance thresholds
        visited_coords = np.array(self.path)
        # Compute distance matrix between all grid points and all visited points
        dists_to_visited = np.linalg.norm(all_coords[:, None, :] - visited_coords[None, :, :], axis=2)
        is_visited = np.any(dists_to_visited < 1e-5, axis=1)
        
        unvisited_mask = torch.tensor(~is_visited, dtype=torch.bool, device=K_post.device)
        
        # Mask out visited spaces securely using negative infinity
        mi_scores[~unvisited_mask] = float('-inf')

        # 5. Fallback to CPU NumPy for your BaseAgent scheduler framework
        scores_np = mi_scores.cpu().numpy()

        # 6. Apply your min-max normalization and spatial travel penalty
        adjusted_scores = self._apply_movement_cost(scores_np, all_coords, gp_model)

        # Return the coordinate that maximizes the cost-adjusted information gain
        return all_coords[np.argmax(adjusted_scores)]


# ----------------------------------------------------------------------
# Manual verification — run: python3 agents.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from core.environment import ScalarFieldEnvironment
    from core.gp_factory import make_gp_model

    N_TEST_STEPS = 20

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )
    all_coords = env.get_all_coords()

    agents = [
        ("MaxVariance",      MaxVarianceAgent(env, config.GRID_SIZE)),
        ("ThompsonSampling", ThompsonSamplingAgent(env, config.GRID_SIZE)),
        ("GP-UCB",           GPUCBAgent(env, config.GRID_SIZE)),
        ("Random",           RandomAgent(env, config.GRID_SIZE)),
        ("IVR",              IVRAgent(env, config.GRID_SIZE)),
        ("MutualInformation", MutualInformationAgent(env, config.GRID_SIZE)),
    ]

    for name, agent in agents:
        gp = make_gp_model()
        for _ in range(N_TEST_STEPS):
            coord       = agent.select_next(all_coords, gp)
            noisy, _    = env.observe(coord)
            gp.update(coord, noisy)
            agent.move(coord)

        path = agent.get_path()
        print(
            f"{name:20s}  step_count={agent.step_count}"
            f"  path_shape={path.shape}"
            f"  n_obs={gp.n_observations}"
        )


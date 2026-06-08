"""Active learning agents: Thompson Sampling, GP-UCB, and Random."""

from abc import ABC, abstractmethod

import numpy as np
import math
from scipy.stats import norm  

import config


# ======================================================================
# Base class
# ======================================================================

class BaseAgent(ABC):
    """Abstract base for all active learning agents.

    Every agent maintains a current position on the grid, a history of
    visited coordinates (the path), and a step counter.  Subclasses must
    implement ``select_next`` to provide their specific acquisition strategy.
    """

    def __init__(self, environment, grid_size, lambda_cost):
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
        self.lambda_cost = lambda_cost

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

    def _apply_movement_cost(self, scores, candidate_coords):
        """Subtract a distance penalty from acquisition scores.

        ``lambda_cost`` balances information gain against navigational
        efficiency: a value of 0 ignores distance entirely (pure information
        seeker), while a large value keeps the agent near its current position
        (efficient but potentially myopic).  The tuned default of 0.1 on a
        [0,1]-normalised grid imposes a mild preference for nearby candidates
        without dominating the information signal.

        Args:
            scores           (np.ndarray): Raw acquisition scores, shape (N,).
            candidate_coords (np.ndarray): Corresponding coordinates, shape (N, 2).

        Returns:
            np.ndarray: Distance-penalised scores, shape (N,).
        """
        distances = np.linalg.norm(
            candidate_coords - self.current_position, axis=1
        )  # Euclidean distance from current position to every candidate
        return scores - self.lambda_cost * distances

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
        adjusted = self._apply_movement_cost(sample, all_coords)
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
# GP-UCB agent
# ======================================================================

class GPUCBAgent(BaseAgent):
    """Active learning agent that selects observations via the GP-UCB rule.

    GP-UCB (Srinivas et al., 2010) is a theoretically grounded acquisition
    function with sublinear cumulative regret bounds.  It provides a
    deterministic but principled baseline against which Thompson Sampling
    can be compared.
    """

    def __init__(self, environment, grid_size, lambda_cost, kappa=2.0):
        """Initialise the GP-UCB agent.

        Args:
            environment  (ScalarFieldEnvironment): The 2D environment to explore.
            grid_size    (int):   Number of grid cells per side.
            lambda_cost  (float): Weight applied to the movement cost term.
            kappa        (float): Exploration parameter.  Higher values favour
                                  high-uncertainty regions; lower values exploit
                                  the current mean estimate more aggressively.
                                  Defaults to 2.0, a common practical choice.
        """
        super().__init__(environment, grid_size, lambda_cost)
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
        adjusted = self._apply_movement_cost(ucb, all_coords)
        return all_coords[np.argmax(adjusted)]


# ======================================================================
# Expected Improvement agent
# ======================================================================


class ExpectedImprovementAgent(BaseAgent):
    """Active learning agent using the Expected Improvement acquisition."""

    def __init__(self, environment, grid_size, lambda_cost, xi=0.01):
        super().__init__(environment, grid_size, lambda_cost)
        self.xi = xi

    def select_next(self, all_coords, gp_model):
        # If GP has no data yet, pick uniformly at random.
        if gp_model.n_observations == 0:
            idx = np.random.randint(len(all_coords))
            return all_coords[idx]

        mean, std = gp_model.predict(all_coords)

        # Best observed (noisy) value so far.
        f_best = max(gp_model.observed_values)

        # Improvement over current best (minus xi).
        imp = mean - f_best - self.xi

        # Initialize EI to absolute zero for all locations
        ei = np.zeros_like(mean)
        
        # Only compute math for coordinates where uncertainty exists (> 0)
        mask = std > 1e-9 

        # Calculate Z safely using the mask
        Z = imp[mask] / std[mask]

        # Use scipy.stats.norm for native, blistering fast vectorization
        Phi = norm.cdf(Z)
        phi = norm.pdf(Z)

        # Apply the standard EI formula strictly inside the mask
        ei[mask] = imp[mask] * Phi + std[mask] * phi
        
        # Ensure numerical rounding errors don't cause negative utilities
        ei = np.maximum(ei, 0.0)

        # Apply your cost-aware lambda penalty
        adjusted = self._apply_movement_cost(ei, all_coords)
        return all_coords[np.argmax(adjusted)]


# ----------------------------------------------------------------------
# Manual verification — run: python3 agents.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    from environment import ScalarFieldEnvironment
    from gp_model import GPModel

    N_TEST_STEPS = 20

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )
    all_coords = env.get_all_coords()

    agents = [
        ("ThompsonSampling", ThompsonSamplingAgent(env, config.GRID_SIZE, config.LAMBDA_COST)),
        ("Random",           RandomAgent(env, config.GRID_SIZE, config.LAMBDA_COST)),
        ("GP-UCB",           GPUCBAgent(env, config.GRID_SIZE, config.LAMBDA_COST)),
        ("ExpectedImprovement", ExpectedImprovementAgent(env, config.GRID_SIZE, config.LAMBDA_COST)),
    ]

    for name, agent in agents:
        gp = GPModel()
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

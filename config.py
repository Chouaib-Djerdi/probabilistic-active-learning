"""Central configuration — all experiment hyperparameters live here."""

# --- Environment ---
GRID_SIZE = 30          # number of cells per side (grid is GRID_SIZE x GRID_SIZE)
N_GAUSSIANS = 8         # number of Gaussian bumps composing the hidden scalar field
NOISE_STD = 0.1         # standard deviation of observation noise

# --- Experiment ---
N_STEPS = 200           # maximum number of observation steps per episode
N_SEEDS = 20            # number of independent runs (different random seeds)
RANDOM_STATE = 42       # global random seed for reproducibility

# --- GP backend ---
GP_BACKEND = "gpytorch"     # belief-model implementation: "sklearn" or "gpytorch"
GP_LENGTH_SCALE = 0.19      # RBF kernel length-scale (shared by both backends)
GP_TIMING_VERBOSE = False   # if True, the gpytorch backend prints every per-update fit time

# --- Decision policy ---
LAMBDA_COST = 1.0       # movement cost weight; 0 = pure information seeker

# --- Output paths ---
RESULTS_DIR = "results/"
FIGURES_DIR = "results/figures/"
DATA_DIR = "results/data/"

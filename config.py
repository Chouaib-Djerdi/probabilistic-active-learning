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
GP_TIMING_VERBOSE = False   # if True, the gpytorch backend prints every per-update fit time

# --- Decision policy ---
LAMBDA_COST = 0.0       # movement cost disabled for primary experiment

# --- Coverage metric ---
COVERAGE_THRESHOLD = 0.1  # posterior std below which a cell is considered "covered"
COVERAGE_TARGET = 0.90    # fraction of grid cells that must be covered to stop early

# --- Output paths ---
RESULTS_DIR = "results/"
FIGURES_DIR = "results/figures/"
DATA_DIR = "results/data/"

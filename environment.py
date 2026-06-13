"""2D scalar field environment with noisy observations."""

import numpy as np

import config


class ScalarFieldEnvironment:
    """A 2D environment containing a hidden scalar field made of Gaussian bumps.

    The agent can only interact with the field through noisy point observations.
    All coordinates live in the unit square [0, 1] x [0, 1], discretised onto
    a regular grid_size x grid_size lattice.
    """

    def __init__(self, grid_size, n_gaussians, noise_std, seed,
                 width_range=(0.05, 0.15)):
        """Construct the environment and generate the hidden scalar field.

        A reproducible RNG is created from ``seed`` and used for both the
        field generation and all future observation noise, so repeated runs
        with the same seed are identical.

        Args:
            grid_size   (int):         Number of grid cells per side.
            n_gaussians (int):         Number of Gaussian basis functions summed
                                       to form the hidden field.
            noise_std   (float):       Standard deviation of the Gaussian
                                       observation noise added to every query.
            seed        (int):         Integer seed for the numpy RNG.
            width_range (tuple):       (min, max) uniform range for Gaussian
                                       widths.  Defaults to (0.05, 0.15).
        """
        self.width_range = width_range
        self.grid_size = grid_size
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)  # single source of randomness

        # --- Build the grid ---
        # Evenly-spaced coordinates in [0, 1] along each axis.
        axis = np.linspace(0, 1, grid_size)
        # xx[i,j] is the x-coord and yy[i,j] the y-coord of cell (i,j).
        xx, yy = np.meshgrid(axis, axis)

        # Flatten grid into a list of (x, y) pairs — shape (N, 2) where N = grid_size².
        self.grid_coords = np.column_stack([xx.ravel(), yy.ravel()])

        # --- Generate the scalar field ---
        field = np.zeros((grid_size, grid_size))
        for _ in range(n_gaussians):
            cx, cy = self.rng.uniform(0.0, 1.0, size=2)   # random center
            amp    = self.rng.uniform(0.5, 1.5)            # random amplitude
            width  = self.rng.uniform(*self.width_range)       # random spread

            # Evaluate this Gaussian bump over the entire grid.
            field += amp * np.exp(
                -((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * width ** 2)
            )

        # Normalise to [0, 1] so amplitudes are comparable across seeds.
        field = (field - field.min()) / (field.max() - field.min())

        self.true_field = field                    # (grid_size, grid_size)
        self.flat_field = field.ravel()            # (grid_size*grid_size,)

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def observe(self, coord):
        """Query the field at a grid coordinate and return a noisy reading.

        ``coord`` must be an exact element of ``get_all_coords()``; the agent
        always selects from the discrete grid, so no snapping is required.
        The noiseless true value is returned as a second output for logging
        and diagnostics only — the agent must never use it for decision-making.

        Args:
            coord (np.ndarray): Grid coordinate to query, shape (2,). Must be
                                 an exact point from ``get_all_coords()``.

        Returns:
            tuple:
                noisy_obs (float): True field value plus zero-mean Gaussian
                                   noise with std=``noise_std``.
                true_val  (float): Noiseless field value at ``coord``.
        """
        idx      = self._coord_to_index(coord)           # O(1) direct lookup
        true_val = float(self.flat_field[idx])
        noise    = self.rng.normal(0.0, self.noise_std)  # single noise sample
        return true_val + noise, true_val

    def get_all_coords(self):
        """Return every grid coordinate as a 2-D array.

        Args:
            None

        Returns:
            np.ndarray: All grid coordinates, shape (grid_size*grid_size, 2).
        """
        return self.grid_coords

    def get_true_field(self):
        """Return the full hidden scalar field (for visualisation only).

        Args:
            None

        Returns:
            np.ndarray: True field values, shape (grid_size, grid_size).
        """
        return self.true_field

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _coord_to_index(self, coord):
        """Convert a grid coordinate to its flat index in O(1).

        Relies on the regular spacing of ``np.linspace(0, 1, grid_size)``:
        multiplying by (grid_size - 1) and rounding recovers the integer
        row/column indices exactly for any coordinate that came from the grid.

        Args:
            coord (np.ndarray): Grid coordinate, shape (2,).

        Returns:
            int: Flat index into ``self.grid_coords`` / ``self.flat_field``.
        """
        n = self.grid_size - 1
        # x maps to column j, y maps to row i (matches meshgrid convention).
        j = int(round(coord[0] * n))  # column index
        i = int(round(coord[1] * n))  # row index
        return i * self.grid_size + j


# ----------------------------------------------------------------------
# Manual verification — run: python3 environment.py
# ----------------------------------------------------------------------

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    import os

    os.makedirs(config.FIGURES_DIR, exist_ok=True)

    env = ScalarFieldEnvironment(
        grid_size=config.GRID_SIZE,
        n_gaussians=config.N_GAUSSIANS,
        noise_std=config.NOISE_STD,
        seed=config.RANDOM_STATE,
    )

    # Sample 5 coords directly from the grid (as the agent will do).
    rng = np.random.default_rng(0)
    all_coords = env.get_all_coords()
    chosen = all_coords[rng.choice(len(all_coords), size=5, replace=False)]

    print("Five random grid observations (coord → noisy_obs, true_val):")
    for coord in chosen:
        noisy, true = env.observe(coord)
        print(f"  coord={coord.round(3)}  true={true:.4f}  noisy={noisy:.4f}")

    # Plot the hidden field for visual inspection.
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(
        env.get_true_field(),
        origin="lower",
        extent=[0, 1, 0, 1],
        cmap="viridis",
    )
    fig.colorbar(im, ax=ax, label="Field value")
    ax.set_title("True scalar field (verification)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.tight_layout()

    out = os.path.join(config.FIGURES_DIR, "true_field_test.png")
    fig.savefig(out, dpi=150)
    print(f"\nFigure saved to {out}")

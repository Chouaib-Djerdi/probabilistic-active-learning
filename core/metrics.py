"""Reconstruction quality metrics — pure NumPy, no GP-backend dependency.

All functions accept flat 1-D arrays of shape (N,) where N = GRID_SIZE².
They are called once per step inside the episode loop to build per-step
metric curves.
"""

import numpy as np


def compute_mae(pred_mean, true_field):
    """Mean Absolute Error between the GP posterior mean and the true field.

    Args:
        pred_mean  (np.ndarray): Predicted mean values, shape (N,).
        true_field (np.ndarray): Ground-truth field values, shape (N,).

    Returns:
        float: MAE averaged over all grid cells.
    """
    return float(np.mean(np.abs(pred_mean - true_field)))


def compute_rmse(pred_mean, true_field):
    """Root Mean Squared Error between the GP posterior mean and the true field.

    Args:
        pred_mean  (np.ndarray): Predicted mean values, shape (N,).
        true_field (np.ndarray): Ground-truth field values, shape (N,).

    Returns:
        float: RMSE over all grid cells.
    """
    return float(np.sqrt(np.mean((pred_mean - true_field) ** 2)))


def compute_nlpd(pred_mean, pred_std, true_field):
    """Negative Log Predictive Density under a Gaussian predictive distribution.

    Evaluates how well-calibrated the GP's uncertainty is by measuring the
    log-likelihood of the true field values under N(pred_mean, pred_std²).

    Formula per grid cell:
        nlpd_i = 0.5 * log(2π σ²) + (y_true - μ)² / (2 σ²)

    A lower NLPD indicates better calibration: the model's uncertainty
    envelopes closely match the actual errors.

    Args:
        pred_mean  (np.ndarray): Predicted mean values, shape (N,).
        pred_std   (np.ndarray): Predicted standard deviations, shape (N,).
        true_field (np.ndarray): Ground-truth field values, shape (N,).

    Returns:
        float: Mean NLPD averaged over all grid cells.
    """
    variance = pred_std ** 2 + 1e-8   # epsilon guard against zero variance
    nlpd_per_cell = (
        0.5 * np.log(2.0 * np.pi * variance)
        + (true_field - pred_mean) ** 2 / (2.0 * variance)
    )
    return float(np.mean(nlpd_per_cell))

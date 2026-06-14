"""GP backend factory — constructs the GPyTorch belief model.

Provides a single entry point ``make_gp_model()`` that returns a fresh
GPyTorch exact-GP instance.  All callers obtain the model through this
factory so that future backend changes remain transparent.
"""

import config


def make_gp_model():
    """Construct a fresh GP belief model.

    Returns:
        GPModelGPyTorch: An object implementing the GP interface (update,
        predict, sample_posterior, get_mean_map, get_uncertainty_map,
        n_observations).
    """
    from core.gp_model_gpytorch import GPModelGPyTorch
    return GPModelGPyTorch()


def backend_device_description():
    """Return a one-line description of the active backend and its device.

    Returns:
        str: e.g. ``"gpytorch (cuda — NVIDIA GeForce RTX 4060 Laptop GPU)"``
             or ``"gpytorch (cpu)"``.
    """
    from core.gp_model_gpytorch import device_description
    return f"gpytorch ({device_description()})"

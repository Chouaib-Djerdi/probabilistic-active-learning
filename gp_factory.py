"""GP backend selection — constructs the belief model named by ``config.GP_BACKEND``.

Both backends expose the same interface (update / predict / sample_posterior /
map helpers), so callers obtain one via ``make_gp_model()`` and use it without
knowing which implementation is behind it.  Heavy imports (torch / gpytorch) are
deferred until the gpytorch backend is actually requested, so a pure
scikit-learn run never pays the torch import cost.
"""

import config

_VALID_BACKENDS = ("sklearn", "gpytorch")


def _backend_name():
    """Return the configured backend name, normalised and validated."""
    name = getattr(config, "GP_BACKEND", "sklearn").lower()
    if name not in _VALID_BACKENDS:
        raise ValueError(
            f"Unknown GP_BACKEND {name!r}; expected one of {_VALID_BACKENDS}."
        )
    return name


def make_gp_model():
    """Construct a fresh GP belief model for the configured backend.

    Returns:
        An object implementing the GPModel interface (update, predict,
        sample_posterior, get_mean_map, get_uncertainty_map, n_observations).
    """
    name = _backend_name()
    if name == "gpytorch":
        from gp_model_gpytorch import GPModelGPyTorch
        return GPModelGPyTorch()

    from gp_model import GPModel
    return GPModel()


def backend_device_description():
    """Return a one-line description of the active backend and its device.

    Returns:
        str: e.g. ``"gpytorch (cuda — NVIDIA GeForce RTX 4060 Laptop GPU)"`` or
             ``"scikit-learn (cpu)"``.
    """
    name = _backend_name()
    if name == "gpytorch":
        from gp_model_gpytorch import device_description
        return f"gpytorch ({device_description()})"
    return "scikit-learn (cpu)"

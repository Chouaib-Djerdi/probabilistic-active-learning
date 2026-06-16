import numpy as np
import torch
import config

def static_lambda_scheduler(step, total_steps, gp_model, base_val=None):
    """Returns a fixed movement penalty factor.
    
    Defaults dynamically to config.LAMBDA_COST if no explicit override is provided.
    """
    if base_val is None:
        base_val = getattr(config, 'LAMBDA_COST', 0.5)
    return base_val

def budget_decay_lambda_scheduler(step, total_steps, gp_model, lambda_max=None):
    """Enforces strict path regularization only near the operational deadline.
    
    Starts at 0.0 and scales linearly up to lambda_max. Defaults dynamically 
    to config.LAMBDA_COST if no explicit override is provided.
    """
    if lambda_max is None:
        lambda_max = getattr(config, 'LAMBDA_COST', 0.5)
    return lambda_max * (step / total_steps)

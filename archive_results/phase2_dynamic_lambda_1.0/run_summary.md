# Run Summary: phase2_dynamic_lambda_1.0

**Archived on:** 2026-06-15 20:06:46

## Configuration Snapshot

| Parameter | Value |
|---|---|
| N_STEPS | 200 |
| N_SEEDS | 20 |
| GRID_SIZE | 30 |
| N_GAUSSIANS | 8 |
| NOISE_STD | 0.1 |
| GP_LENGTH_SCALE | 0.19 |
| LAMBDA_COST | 1.0 |
| RANDOM_STATE | 42 |

## Final Metrics (Mean across seeds)

| Agent | MAE@final | RMSE@final | NLPD@final | Dist |
|---|---|---|---|---|
| IVR_Static | 0.0485 | 0.0678 | -0.8095 | 56.70 |
| IVR | 0.0485 | 0.0678 | -0.8095 | 56.70 |
| IVR_BudgetDecay | 0.0488 | 0.0691 | -0.7465 | 75.92 |
| MaxVariance_Static | 0.0503 | 0.0707 | -0.7977 | 47.34 |
| MaxVariance | 0.0503 | 0.0707 | -0.7977 | 47.34 |
| MaxVariance_BudgetDecay | 0.0503 | 0.0708 | -0.7600 | 69.94 |
| Random | 0.0523 | 0.0735 | -0.7915 | 107.90 |
| GP_UCB | 0.3291 | 0.3889 | 4.3673 | 2.42 |
| ThompsonSampling | 0.3608 | 0.4363 | 3.7863 | 2.99 |

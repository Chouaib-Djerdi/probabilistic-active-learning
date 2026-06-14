# Run Summary: milestone_2_normalized_static_lambda_0.5

**Archived on:** 2026-06-13 21:53:57

## Configuration Snapshot

| Parameter | Value |
|---|---|
| N_STEPS | 200 |
| N_SEEDS | 20 |
| GRID_SIZE | 30 |
| N_GAUSSIANS | 8 |
| NOISE_STD | 0.1 |
| GP_LENGTH_SCALE | 0.19 |
| LAMBDA_COST | 0.5 |
| RANDOM_STATE | 42 |

## Final Metrics (Mean across seeds)

| Agent | MAE@final | RMSE@final | NLPD@final | Dist |
|---|---|---|---|---|
| IVR | 0.0496 | 0.0691 | -0.7409 | 73.83 |
| Random | 0.0523 | 0.0735 | -0.7915 | 107.90 |
| MaxVariance | 0.0531 | 0.0726 | -0.7190 | 62.16 |
| ThompsonSampling | 0.1623 | 0.2073 | 0.3527 | 8.41 |
| GP_UCB | 0.2029 | 0.2484 | 1.0409 | 5.37 |

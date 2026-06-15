# Run Summary: milestone_1_unconstrained_lambda_0.0

**Archived on:** 2026-06-13 14:02:48

## Configuration Snapshot

| Parameter | Value |
|---|---|
| N_STEPS | 200 |
| N_SEEDS | 20 |
| GRID_SIZE | 30 |
| N_GAUSSIANS | 8 |
| NOISE_STD | 0.1 |
| GP_LENGTH_SCALE | 0.19 |
| LAMBDA_COST | 0.0 |
| RANDOM_STATE | 42 |

## Final Metrics (Mean across seeds)

| Agent | MAE@final | RMSE@final | NLPD@final | Dist |
|---|---|---|---|---|
| IVR | 0.0487 | 0.0679 | -0.8163 | 122.79 |
| MaxVariance | 0.0519 | 0.0721 | -0.7159 | 131.45 |
| Random | 0.0523 | 0.0735 | -0.7915 | 107.90 |
| ThompsonSampling | 0.1079 | 0.1421 | -0.2265 | 26.81 |
| GP_UCB | 0.1498 | 0.1849 | 0.1110 | 13.37 |

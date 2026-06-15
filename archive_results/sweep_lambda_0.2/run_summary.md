# Run Summary: sweep_lambda_0.2

**Archived on:** 2026-06-13 22:04:51

## Configuration Snapshot

| Parameter | Value |
|---|---|
| N_STEPS | 200 |
| N_SEEDS | 20 |
| GRID_SIZE | 30 |
| N_GAUSSIANS | 8 |
| NOISE_STD | 0.1 |
| GP_LENGTH_SCALE | 0.19 |
| LAMBDA_COST | 0.2 |
| RANDOM_STATE | 42 |

## Final Metrics (Mean across seeds)

| Agent | MAE@final | RMSE@final | NLPD@final | Dist |
|---|---|---|---|---|
| IVR | 0.0486 | 0.0673 | -0.8238 | 91.53 |
| MaxVariance | 0.0519 | 0.0722 | -0.7341 | 83.79 |
| Random | 0.0523 | 0.0735 | -0.7915 | 107.90 |
| ThompsonSampling | 0.1304 | 0.1651 | -0.0201 | 14.84 |
| GP_UCB | 0.1656 | 0.2045 | 0.2218 | 7.73 |

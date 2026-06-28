import argparse
import csv
import json
import os
from collections import Counter


def parse_args():
    parser = argparse.ArgumentParser(description="Inspect best_lambda distribution from a dataset CSV.")
    parser.add_argument(
        "--dataset",
        default=os.path.join("results", "test_lambda_dataset_h3", "lambda_dataset.csv"),
        help="Path to lambda_dataset.csv",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="Path to output histogram PNG. Defaults to <dataset_dir>/best_lambda_hist.png",
    )
    return parser.parse_args()


args = parse_args()
csv_path = args.dataset
out_png = args.out or os.path.join(os.path.dirname(csv_path), "best_lambda_hist.png")

vals = []
seed_vals = []
try:
    import pandas as pd

    df = pd.read_csv(csv_path)
    if 'best_lambda' in df.columns:
        vals = df['best_lambda'].astype(float).values.tolist()
        if 'seed' in df.columns:
            seed_vals = df['seed'].astype(int).values.tolist()
    elif ' best_lambda' in df.columns:
        vals = df[' best_lambda'].astype(float).values.tolist()
except Exception:
    with open(csv_path, newline='') as fh:
        reader = csv.DictReader(fh)
        key = 'best_lambda' if 'best_lambda' in reader.fieldnames else reader.fieldnames[-2]
        seed_key = 'seed' if 'seed' in reader.fieldnames else None
        for row in reader:
            try:
                vals.append(float(row[key]))
                if seed_key is not None:
                    seed_vals.append(int(row[seed_key]))
            except Exception:
                pass

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

arr = np.array(vals, dtype=float)
if arr.size == 0:
    print(json.dumps({'error': 'no values found'}))
    raise SystemExit(1)

stats = {
    'n': int(arr.size),
    'mean': float(np.mean(arr)),
    'median': float(np.median(arr)),
    'std': float(np.std(arr, ddof=0)),
    'p10': float(np.quantile(arr, 0.10)),
    'p25': float(np.quantile(arr, 0.25)),
    'p75': float(np.quantile(arr, 0.75)),
    'p90': float(np.quantile(arr, 0.90)),
    'min': float(np.min(arr)),
    'max': float(np.max(arr)),
    'unique_counts': dict(Counter(arr.tolist())),
    'frac_ge_0_8': float(np.mean(arr >= 0.8)),
    'frac_ge_0_9': float(np.mean(arr >= 0.9)),
}

if seed_vals and len(seed_vals) == len(vals):
    seed_vals_np = np.array(seed_vals, dtype=int)
    seed_means = []
    for seed in np.unique(seed_vals_np):
        seed_means.append(float(np.mean(arr[seed_vals_np == seed])))
    stats['seed_mean_summary'] = {
        'n_seeds': int(len(seed_means)),
        'mean_of_seed_means': float(np.mean(seed_means)),
        'std_of_seed_means': float(np.std(seed_means, ddof=0)),
        'min_seed_mean': float(np.min(seed_means)),
        'max_seed_mean': float(np.max(seed_means)),
    }

print(json.dumps(stats, indent=2))

os.makedirs(os.path.dirname(out_png), exist_ok=True)
plt.figure(figsize=(4,3))
plt.hist(arr, bins=11, range=(0.0,1.0), edgecolor='black')
plt.xlabel('best_lambda')
plt.ylabel('count')
plt.tight_layout()
plt.savefig(out_png)
print('saved', out_png)

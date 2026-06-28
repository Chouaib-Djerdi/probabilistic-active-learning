"""Train a baseline regressor for the learned lambda scheduler.

The trainer reads the step-level dataset produced by
``utils/build_lambda_dataset.py``, splits episodes by seed so that train /
validation / test remain disjoint, trains a simple regression model to predict
continuous lambda values in [0, 1], evaluates the result, and saves the fitted
artifact for later online use.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

DEFAULT_DATASET_PATH = os.path.join("results", "data", "lambda_dataset.csv")
DEFAULT_MODEL_DIR = os.path.join("results", "lambda_model")
DEFAULT_RANDOM_STATE = 42


def _load_csv_rows(path):
	with open(path, "r", encoding="utf-8") as f:
		reader = csv.DictReader(f)
		rows = [{(k or "").strip(): v for k, v in row.items()} for row in reader]
		fieldnames = [(name or "").strip() for name in (reader.fieldnames or [])]
	return rows, fieldnames


def _load_metadata(dataset_path):
	meta_path = os.path.join(os.path.dirname(dataset_path), "lambda_dataset_meta.json")
	if not os.path.exists(meta_path):
		return {}
	with open(meta_path, "r", encoding="utf-8") as f:
		return json.load(f)


def _to_float(value):
	if value is None or value == "":
		return float("nan")
	return float(value)


def _split_seeds(seed_values, random_state=DEFAULT_RANDOM_STATE, train_ratio=0.7, val_ratio=0.15):
	seed_values = list(seed_values)
	if len(seed_values) < 3:
		raise ValueError("Need at least 3 seeds to create train/val/test splits.")

	rng = np.random.default_rng(random_state)
	rng.shuffle(seed_values)

	n_total = len(seed_values)
	n_train = max(1, int(round(n_total * train_ratio)))
	n_val = max(1, int(round(n_total * val_ratio)))
	if n_train + n_val >= n_total:
		n_val = max(1, n_total - n_train - 1)
	test_count = n_total - n_train - n_val
	if test_count < 1:
		n_train = max(1, n_train - 1)
		test_count = n_total - n_train - n_val

	train_seeds = seed_values[:n_train]
	val_seeds = seed_values[n_train:n_train + n_val]
	test_seeds = seed_values[n_train + n_val:]
	return train_seeds, val_seeds, test_seeds


def _rows_to_matrix(rows, feature_columns, label_column):
	x = np.array([[ _to_float(row[col]) for col in feature_columns] for row in rows], dtype=float)
	y = np.array([_to_float(row[label_column]) for row in rows], dtype=float)
	return x, y


def _filter_rows(rows, allowed_seeds):
	allowed = {int(seed) for seed in allowed_seeds}
	return [row for row in rows if int(row["seed"]) in allowed]


def _evaluate_split(model, rows, feature_columns, label_column):
	x, y_true = _rows_to_matrix(rows, feature_columns, label_column)
	y_pred = np.clip(model.predict(x), 0.0, 1.0)
	ms_error = mean_squared_error(y_true, y_pred)
	return {
		"n_rows": int(len(rows)),
		"mae": float(mean_absolute_error(y_true, y_pred)),
		"rmse": float(np.sqrt(ms_error)),
		"r2": float(r2_score(y_true, y_pred)),
		"pred_mean": float(np.mean(y_pred)),
		"pred_std": float(np.std(y_pred)),
	}


def train_model(dataset_path=DEFAULT_DATASET_PATH, model_dir=DEFAULT_MODEL_DIR, random_state=DEFAULT_RANDOM_STATE):
	rows, fieldnames = _load_csv_rows(dataset_path)
	metadata = _load_metadata(dataset_path)

	label_column = metadata.get("label_column", "best_lambda")
	feature_columns = metadata.get("training_feature_columns") or [
		"episode_step",
		"episode_step_norm",
		"remaining_budget_ratio",
		"cumulative_path_distance",
		"pos_x",
		"pos_y",
		"pos_x_norm",
		"pos_y_norm",
		"visited_points",
		"visited_ratio",
		"posterior_mean_mean",
		"posterior_std_mean",
		"posterior_std_max",
		"posterior_std_std",
	]
	feature_columns = [col for col in feature_columns if col in fieldnames]
	if not feature_columns:
		raise ValueError("No usable feature columns were found in the dataset.")

	seed_values = sorted({int(row["seed"]) for row in rows})
	train_seeds, val_seeds, test_seeds = _split_seeds(seed_values, random_state=random_state)

	train_rows = _filter_rows(rows, train_seeds)
	val_rows = _filter_rows(rows, val_seeds)
	test_rows = _filter_rows(rows, test_seeds)

	if not train_rows or not val_rows or not test_rows:
		raise ValueError("One of the dataset splits is empty; collect more seeds.")

	x_train, y_train = _rows_to_matrix(train_rows, feature_columns, label_column)
	model = RandomForestRegressor(
		n_estimators=300,
		min_samples_leaf=3,
		random_state=random_state,
		n_jobs=-1,
	)
	model.fit(x_train, y_train)

	metrics = {
		"train": _evaluate_split(model, train_rows, feature_columns, label_column),
		"val": _evaluate_split(model, val_rows, feature_columns, label_column),
		"test": _evaluate_split(model, test_rows, feature_columns, label_column),
	}

	os.makedirs(model_dir, exist_ok=True)
	model_path = os.path.join(model_dir, "lambda_regressor.pkl")
	metrics_path = os.path.join(model_dir, "lambda_regressor_metrics.json")
	artifact = {
		"model": model,
		"feature_columns": feature_columns,
		"label_column": label_column,
		"random_state": random_state,
		"train_seeds": train_seeds,
		"val_seeds": val_seeds,
		"test_seeds": test_seeds,
		"dataset_path": dataset_path,
		"metadata": metadata,
		"metrics": metrics,
	}
	with open(model_path, "wb") as f:
		pickle.dump(artifact, f)
	with open(metrics_path, "w", encoding="utf-8") as f:
		json.dump(metrics, f, indent=2)

	return {
		"model_path": model_path,
		"metrics_path": metrics_path,
		"feature_columns": feature_columns,
		"label_column": label_column,
		"train_seeds": train_seeds,
		"val_seeds": val_seeds,
		"test_seeds": test_seeds,
		"metrics": metrics,
	}


def _parse_args():
	parser = argparse.ArgumentParser(description="Train a baseline lambda regressor.")
	parser.add_argument("--dataset", default=DEFAULT_DATASET_PATH, help="Path to lambda_dataset.csv")
	parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, help="Directory for the trained model artifact")
	parser.add_argument("--random-state", type=int, default=DEFAULT_RANDOM_STATE, help="Seed for the seed-level split")
	return parser.parse_args()


def main():
	args = _parse_args()
	result = train_model(dataset_path=args.dataset, model_dir=args.model_dir, random_state=args.random_state)
	print(json.dumps(result, indent=2))


if __name__ == "__main__":
	main()
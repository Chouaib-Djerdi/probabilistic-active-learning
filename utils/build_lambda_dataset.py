"""Build a step-level dataset for learning a dynamic lambda scheduler.

The builder runs multiple independent episodes with fresh environments, using
IVR as the behaviour policy. For every step, it logs a feature vector from
the current belief state and an offline lambda label obtained by sweeping a
small grid of candidate lambda values and choosing the one with the best
one-step trade-off score.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
from core.agents import IVRAgent
from core.environment import ScalarFieldEnvironment
from core.gp_factory import make_gp_model


DEFAULT_LAMBDA_GRID = np.linspace(0.0, 1.0, 11)

PRE_ACTION_FEATURE_COLUMNS = [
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

POST_ACTION_COLUMNS = [
	"selected_x",
	"selected_y",
	"movement_distance",
	"obs_noisy",
	"obs_true",
	"next_posterior_mean_mean",
	"next_posterior_std_mean",
	"next_posterior_std_max",
	"next_posterior_std_std",
]

CSV_COLUMNS = PRE_ACTION_FEATURE_COLUMNS + ["seed"] + POST_ACTION_COLUMNS + ["best_lambda", "best_lambda_score"]

DEFAULT_HORIZON = 3

def _coord_features(position, grid_size):
	axis = np.linspace(0.0, 1.0, grid_size)
	x = float(position[0])
	y = float(position[1])
	x_norm = float(np.argmin(np.abs(axis - x)) / max(grid_size - 1, 1))
	y_norm = float(np.argmin(np.abs(axis - y)) / max(grid_size - 1, 1))
	return x, y, x_norm, y_norm


def _posterior_summary(gp_model, all_coords):
	mean, std = gp_model.predict(all_coords)
	return {
		"posterior_mean_mean": float(np.mean(mean)) if len(mean) else 0.0,
		"posterior_std_mean": float(np.mean(std)) if len(std) else 0.0,
		"posterior_std_max": float(np.max(std)) if len(std) else 0.0,
		"posterior_std_std": float(np.std(std)) if len(std) else 0.0,
	}


def extract_step_features(agent, gp_model, all_coords, step_index, total_steps, budget_limit):
	path = np.asarray(agent.path, dtype=float)
	if len(path) > 1:
		cumulative_path_distance = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
	else:
		cumulative_path_distance = 0.0

	visited_points = len(agent.path) - 1
	x, y, x_norm, y_norm = _coord_features(agent.current_position, agent.grid_size)
	posterior = _posterior_summary(gp_model, all_coords)

	return {
		"episode_step": int(step_index),
		"episode_step_norm": float(step_index / max(total_steps - 1, 1)),
		"remaining_budget_ratio": float((budget_limit - step_index) / max(budget_limit, 1)),
		"cumulative_path_distance": cumulative_path_distance,
		"pos_x": x,
		"pos_y": y,
		"pos_x_norm": x_norm,
		"pos_y_norm": y_norm,
		"visited_points": int(visited_points),
		"visited_ratio": float(visited_points / max(all_coords.shape[0], 1)),
		**posterior,
	}


def _clone_agent_state(agent):
	clone = IVRAgent(environment=agent.environment, grid_size=agent.grid_size)
	clone.current_position = np.asarray(agent.current_position, dtype=float).copy()
	clone.path = [np.asarray(p, dtype=float).copy() for p in agent.path]
	clone.step_count = int(agent.step_count)
	return clone


def _simulate_lambda_score(agent, gp_model, env, all_coords, lambda_value, horizon=DEFAULT_HORIZON, alpha=0.25):
	"""Simulate a fixed-lambda rollout for `horizon` steps and return a scalar score.

	The simulation uses the environment's true field (no observation noise)
	for deterministic labelling. The score trades off reconstruction error,
	posterior uncertainty, and total movement across the rollout.
	"""
	candidate_agent = _clone_agent_state(agent)
	candidate_gp = make_gp_model()

	# Copy GP observed state into the simulation clone
	if getattr(gp_model, "observed_coords", None):
		candidate_gp.observed_coords = [np.asarray(coord, dtype=float).copy() for coord in gp_model.observed_coords]
		candidate_gp.observed_values = [float(value) for value in gp_model.observed_values]
		candidate_gp._y_mean = float(gp_model._y_mean)
		candidate_gp._y_std = float(gp_model._y_std)
		candidate_gp.is_fitted = gp_model.is_fitted
		candidate_gp._rebuild()

	def fixed_lambda_scheduler(step, total_steps, gp):
		return float(lambda_value)

	candidate_agent.lambda_scheduler = fixed_lambda_scheduler

	total_movement = 0.0
	# Perform H-step deterministic rollout using true field values
	for _ in range(int(horizon)):
		coord = candidate_agent.select_next(all_coords, candidate_gp)
		prev_pos = candidate_agent.current_position.copy()
		candidate_agent.move(coord)
		total_movement += float(np.linalg.norm(coord - prev_pos))

		# Use the noiseless true value for labelling consistency
		idx = env._coord_to_index(coord)
		true_value = float(env.flat_field[idx])
		candidate_gp.update(coord, true_value)

	mean, std = candidate_gp.predict(all_coords)
	rmse = float(np.sqrt(((mean - env.flat_field) ** 2).mean()))
	uncertainty = float(np.mean(std))

	score = rmse + 0.25 * uncertainty + alpha * total_movement
	return float(score)


def label_best_lambda(agent, gp_model, env, all_coords, lambda_grid, horizon=DEFAULT_HORIZON):
	scores = [
		_simulate_lambda_score(agent, gp_model, env, all_coords, lam, horizon=horizon)
		for lam in lambda_grid
	]
	best_index = int(np.argmin(scores))
	return float(lambda_grid[best_index]), float(scores[best_index])


def run_episode_rows(seed, lambda_grid=DEFAULT_LAMBDA_GRID, width_range=None, horizon=DEFAULT_HORIZON):
	env_kwargs = {} if width_range is None else {"width_range": width_range}
	print(f"  [seed {seed}] starting episode", flush=True)
	env = ScalarFieldEnvironment(
		grid_size=config.GRID_SIZE,
		n_gaussians=config.N_GAUSSIANS,
		noise_std=config.NOISE_STD,
		seed=seed,
		**env_kwargs,
	)
	gp = make_gp_model()
	agent = IVRAgent(environment=env, grid_size=config.GRID_SIZE)
	all_coords = env.get_all_coords()

	rows = []
	for step_index in range(config.N_STEPS):
		if step_index == 0 or (step_index + 1) % 25 == 0 or step_index + 1 == config.N_STEPS:
			print(f"  [seed {seed}] step {step_index + 1}/{config.N_STEPS}", flush=True)
		features = extract_step_features(
			agent=agent,
			gp_model=gp,
			all_coords=all_coords,
			step_index=step_index,
			total_steps=config.N_STEPS,
			budget_limit=config.N_STEPS,
		)
		best_lambda, best_score = label_best_lambda(agent, gp, env, all_coords, lambda_grid, horizon=horizon)

		selected_coord = agent.select_next(all_coords, gp)
		prev_position = agent.current_position.copy()
		agent.move(selected_coord)
		noisy_obs, true_val = env.observe(selected_coord)
		gp.update(selected_coord, noisy_obs)

		next_posterior = _posterior_summary(gp, all_coords)
		features.update({
			"seed": int(seed),
			"selected_x": float(selected_coord[0]),
			"selected_y": float(selected_coord[1]),
			"movement_distance": float(np.linalg.norm(selected_coord - prev_position)),
			"obs_noisy": float(noisy_obs),
			"obs_true": float(true_val),
			"best_lambda": best_lambda,
			"best_lambda_score": best_score,
			**{f"next_{k}": v for k, v in next_posterior.items()},
		})
		rows.append(features)

	print(f"  [seed {seed}] finished episode ({len(rows)} rows)", flush=True)

	return rows


def build_dataset(output_dir=config.DATA_DIR, seeds=None, lambda_grid=DEFAULT_LAMBDA_GRID, width_range=None, horizon=DEFAULT_HORIZON):
	os.makedirs(output_dir, exist_ok=True)
	seed_values = list(range(config.N_SEEDS)) if seeds is None else list(seeds)

	rows = []
	print(f"Building lambda dataset for {len(seed_values)} episodes...", flush=True)
	for index, seed in enumerate(seed_values, start=1):
		print(f"Episode {index}/{len(seed_values)}", flush=True)
		rows.extend(run_episode_rows(seed, lambda_grid=lambda_grid, width_range=width_range, horizon=horizon))

	if not rows:
		raise RuntimeError("No rows were generated for the lambda dataset.")

	fieldnames = CSV_COLUMNS
	clean_rows = [{name: row[name] for name in fieldnames} for row in rows]
	csv_path = os.path.join(output_dir, "lambda_dataset.csv")
	meta_path = os.path.join(output_dir, "lambda_dataset_meta.json")

	with open(csv_path, "w", newline="", encoding="utf-8") as f:
		writer = csv.DictWriter(f, fieldnames=fieldnames)
		writer.writeheader()
		writer.writerows(clean_rows)

	metadata = {
		"n_rows": len(rows),
		"n_seeds": len(seed_values),
		"n_steps": int(config.N_STEPS),
		"grid_size": int(config.GRID_SIZE),
		"lambda_grid": [float(x) for x in lambda_grid],
		"horizon": int(horizon),
		"behavior_policy": "IVR",
		"feature_columns": [name for name in fieldnames if name not in {"seed", "best_lambda", "best_lambda_score"}],
		"training_feature_columns": [name for name in PRE_ACTION_FEATURE_COLUMNS if name in fieldnames],
		"label_column": "best_lambda",
		"score_column": "best_lambda_score",
	}
	with open(meta_path, "w", encoding="utf-8") as f:
		json.dump(metadata, f, indent=2)

	print(f"Saved {len(rows)} rows to {csv_path}", flush=True)
	print(f"Saved metadata to {meta_path}", flush=True)

	return {"csv_path": csv_path, "meta_path": meta_path, "n_rows": len(rows)}


def parse_args():
	parser = argparse.ArgumentParser(description="Build a step-level lambda dataset.")
	parser.add_argument("--output-dir", default=config.DATA_DIR, help="Directory for the CSV and metadata files.")
	parser.add_argument("--seeds", type=int, default=None, help="Number of seeds to collect (defaults to config.N_SEEDS).")
	parser.add_argument("--steps", type=int, default=None, help="Override config.N_STEPS for dataset collection.")
	parser.add_argument("--lambda-grid", type=float, nargs="*", default=None, help="Candidate lambda values in [0, 1].")
	parser.add_argument("--horizon", type=int, default=None, help="Rollout horizon (H) used for label simulation. Defaults to 3.")
	return parser.parse_args()


def main():
	args = parse_args()
	original_steps = config.N_STEPS

	try:
		if args.steps is not None:
			config.N_STEPS = int(args.steps)

		lambda_grid = np.array(args.lambda_grid, dtype=float) if args.lambda_grid else DEFAULT_LAMBDA_GRID
		seed_values = range(args.seeds) if args.seeds is not None else None
		horizon = int(args.horizon) if args.horizon is not None else DEFAULT_HORIZON
		result = build_dataset(
			output_dir=args.output_dir,
			seeds=seed_values,
			lambda_grid=lambda_grid,
			horizon=horizon,
		)
		print(json.dumps(result, indent=2))
	finally:
		config.N_STEPS = original_steps


if __name__ == "__main__":
	main()

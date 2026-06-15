"""Archive the current results/ directory to an archive_results/ subfolder."""

import os
import sys
import shutil
import datetime
import numpy as np

import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
# We import config directly to snapshot its state
import config

def main():
    if len(sys.argv) != 2:
        print("Usage: python archive_run.py <folder_name>")
        sys.exit(1)

    folder_name = sys.argv[1]
    archive_base = "archive_results"
    target_dir = os.path.join(archive_base, folder_name)

    if os.path.exists(target_dir):
        print(f"Error: Target directory '{target_dir}' already exists.")
        sys.exit(1)

    # 1. Copy results directory safely
    source_dir = "results"
    if not os.path.exists(source_dir):
        print(f"Error: Source directory '{source_dir}' does not exist.")
        sys.exit(1)

    shutil.copytree(source_dir, target_dir)

    # 2. Copy config.py
    shutil.copy2("config.py", os.path.join(target_dir, "config_snapshot.py"))

    # 3. Read .npy dictionaries and extract final metrics
    data_dir = os.path.join(target_dir, "data")
    metrics_summary = {}

    if os.path.exists(data_dir):
        for f in os.listdir(data_dir):
            if f.endswith("_raw.npy"):
                agent_name = f.replace("_raw.npy", "")
                raw_data = np.load(os.path.join(data_dir, f), allow_pickle=True)
                
                # raw_data is a list of episode dicts (one per seed)
                mae_finals = []
                rmse_finals = []
                nlpd_finals = []
                dist_finals = []
                
                for episode in raw_data:
                    mae_finals.append(episode['mae'][-1])
                    rmse_finals.append(episode['rmse'][-1])
                    nlpd_finals.append(episode['nlpd'][-1])
                    dist_finals.append(episode['distance'][-1])
                
                metrics_summary[agent_name] = {
                    'mae': np.mean(mae_finals),
                    'rmse': np.mean(rmse_finals),
                    'nlpd': np.mean(nlpd_finals),
                    'dist': np.mean(dist_finals),
                }

    # 4. Generate run_summary.md
    summary_path = os.path.join(target_dir, "run_summary.md")
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"# Run Summary: {folder_name}\n\n")
        f.write(f"**Archived on:** {now_str}\n\n")
        
        f.write("## Configuration Snapshot\n\n")
        f.write("| Parameter | Value |\n")
        f.write("|---|---|\n")
        f.write(f"| N_STEPS | {config.N_STEPS} |\n")
        f.write(f"| N_SEEDS | {config.N_SEEDS} |\n")
        f.write(f"| GRID_SIZE | {config.GRID_SIZE} |\n")
        f.write(f"| N_GAUSSIANS | {config.N_GAUSSIANS} |\n")
        f.write(f"| NOISE_STD | {config.NOISE_STD} |\n")
        f.write(f"| GP_LENGTH_SCALE | {config.GP_LENGTH_SCALE} |\n")
        f.write(f"| LAMBDA_COST | {config.LAMBDA_COST} |\n")
        f.write(f"| RANDOM_STATE | {config.RANDOM_STATE} |\n\n")
        
        f.write("## Final Metrics (Mean across seeds)\n\n")
        f.write("| Agent | MAE@final | RMSE@final | NLPD@final | Dist |\n")
        f.write("|---|---|---|---|---|\n")
        
        # Sort by MAE just for presentation clarity
        sorted_agents = sorted(metrics_summary.keys(), key=lambda k: metrics_summary[k]['mae'])
        for agent in sorted_agents:
            m = metrics_summary[agent]
            f.write(f"| {agent} | {m['mae']:.4f} | {m['rmse']:.4f} | {m['nlpd']:.4f} | {m['dist']:.2f} |\n")

    print(f"Archive successfully created at: {target_dir}")
    print(f"Summary written to: {summary_path}")

if __name__ == "__main__":
    main()

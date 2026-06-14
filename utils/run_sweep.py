import os
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt

def run_cmd(cmd):
    print(f"Running: {cmd}")
    subprocess.run(cmd, shell=True, check=True)

def main():
    lambdas_to_run = [0.0, 0.2, 1.0]
    
    # 0.5 is already in results/, let's just archive it to sweep_lambda_0.5
    run_cmd(".venv/bin/python archive_run.py sweep_lambda_0.5")
    
    # Run the rest
    for lam in lambdas_to_run:
        print(f"--- Running sweep for LAMBDA_COST = {lam} ---")
        
        # Modify config.py
        with open("config.py", "r") as f:
            lines = f.readlines()
        with open("config.py", "w") as f:
            for line in lines:
                if line.startswith("LAMBDA_COST ="):
                    f.write(f"LAMBDA_COST = {lam}       # movement cost weight; 0 = pure information seeker\n")
                else:
                    f.write(line)
        
        run_cmd(".venv/bin/python main.py")
        run_cmd(f".venv/bin/python archive_run.py sweep_lambda_{lam}")

    # Generate Summary Plot
    print("Generating summary plot...")
    lambdas = [0.0, 0.2, 0.5, 1.0]
    agents = ['MaxVariance', 'ThompsonSampling', 'GP_UCB', 'Random', 'IVR']
    colors = {
        'MaxVariance': '#d62728',
        'ThompsonSampling': '#1f77b4',
        'GP_UCB': '#ff7f0e',
        'Random': '#2ca02c',
        'IVR': '#9467bd'
    }
    
    data = {a: {'rmse': [], 'dist': []} for a in agents}
    
    for lam in lambdas:
        arch_dir = f"archive_results/sweep_lambda_{lam}/data"
        for agent in agents:
            try:
                raw = np.load(os.path.join(arch_dir, f"{agent}_raw.npy"), allow_pickle=True)
                rmse_finals = [ep['rmse'][-1] for ep in raw]
                dist_finals = [ep['distance'][-1] for ep in raw]
                data[agent]['rmse'].append(np.mean(rmse_finals))
                data[agent]['dist'].append(np.mean(dist_finals))
            except Exception as e:
                print(f"Error loading {agent} for lambda {lam}: {e}")
                data[agent]['rmse'].append(np.nan)
                data[agent]['dist'].append(np.nan)
                
    plt.figure(figsize=(9, 6))
    for agent in agents:
        plt.plot(data[agent]['dist'], data[agent]['rmse'], marker='o', 
                 color=colors[agent], label=agent, linewidth=2, markersize=8)
                 
    plt.xlabel('Cumulative Path Distance', fontsize=12)
    plt.ylabel('Final RMSE', fontsize=12)
    plt.title('Informational Pareto Frontier: RMSE vs. Distance across LAMBDA_COST sweeps', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('results/lambda_sweep_summary.png', dpi=150)
    
    # Print clean summary chart
    print("\n" + "="*80)
    print(f"{'Agent':<18} | {'Lambda':<6} | {'RMSE@final':<12} | {'Distance':<12}")
    print("="*80)
    for agent in agents:
        for i, lam in enumerate(lambdas):
            r = data[agent]['rmse'][i]
            d = data[agent]['dist'][i]
            print(f"{agent:<18} | {lam:<6} | {r:<12.4f} | {d:<12.2f}")
    print("="*80)

if __name__ == '__main__':
    main()

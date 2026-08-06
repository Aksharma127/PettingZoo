import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

def parse_args():
    p = argparse.ArgumentParser(description="Run training across multiple seeds.")
    p.add_argument("--config", required=True, help="Path to config file.")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="List of seeds to run.")
    p.add_argument("--episodes", type=int, default=200, help="Number of episodes to run for each seed.")
    return p.parse_args()

def main():
    args = parse_args()
    
    cfg = OmegaConf.load(args.config)
    algo_name = cfg.algorithm.name
    env_name = cfg.env.name
    base_log_dir = f"runs/{algo_name}_{env_name}"
    
    returns = []
    
    for seed in args.seeds:
        log_dir = f"{base_log_dir}_seed{seed}"
        print(f"\n[{algo_name.upper()} | {env_name}] Running Seed {seed}...")
        
        cmd = [
            sys.executable, "scripts/train.py",
            "--config", args.config,
            f"training.seed={seed}",
            f"training.num_episodes={args.episodes}",
            f"logging.log_dir={log_dir}"
        ]
        
        subprocess.run(cmd, check=True)
        
        metrics_file = Path(log_dir) / "metrics.csv"
        if not metrics_file.exists():
            print(f"ERROR: {metrics_file} not found.")
            continue
            
        df_long = pd.read_csv(metrics_file)
        df = df_long.pivot_table(index="episode", columns="metric", values="value", aggfunc="last")
        
        if "eval/mean_return" in df.columns:
            final_return = df["eval/mean_return"].dropna().iloc[-1]
            returns.append(final_return)
            print(f"Seed {seed} final eval return: {final_return:.3f}")
        else:
            print(f"ERROR: No eval/mean_return found for seed {seed}.")
            
    if returns:
        mean_ret = np.mean(returns)
        std_ret = np.std(returns)
        print(f"\n{'-'*50}")
        print(f"RESULTS FOR {algo_name.upper()} ON {env_name}")
        print(f"Episodes: {args.episodes} | Seeds: {args.seeds}")
        print(f"Final Eval Return: {mean_ret:.3f} ± {std_ret:.3f}")
        print(f"{'-'*50}\n")
    else:
        print("No results could be aggregated.")

if __name__ == "__main__":
    main()

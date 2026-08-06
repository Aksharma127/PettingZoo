"""
scripts/visualize.py
─────────────────────
Render and/or plot a trained policy.

Usage:
  # Plot training curves from CSV logs
  python scripts/visualize.py --plot \\
      runs/ippo_spread/metrics.csv \\
      runs/maddpg_spread/metrics.csv

  # Render one episode (opens a window or saves frames)
  python scripts/visualize.py \\
      --config configs/ippo_spread.yaml \\
      --checkpoint runs/ippo_spread/checkpoints/best \\
      --render
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.visualizer import Visualizer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize MARL training or episodes.")

    # Reward curve plotting
    parser.add_argument(
        "--plot", nargs="+", metavar="CSV_PATH",
        help="Plot reward curves from one or more metrics.csv files"
    )
    parser.add_argument(
        "--labels", nargs="+",
        help="Legend labels for --plot (must match number of CSVs)"
    )
    parser.add_argument("--save_plot", default=None, help="Save plot to this path instead of showing")

    # Episode rendering
    parser.add_argument("--render",     action="store_true", help="Render one episode")
    parser.add_argument("--config",     default=None, help="Config path (for --render)")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint dir (for --render)")
    parser.add_argument("--seed",       type=int, default=0, help="Episode seed for rendering")

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.plot:
        Visualizer.plot_reward_curves(
            csv_paths=args.plot,
            labels=args.labels,
            smoothing=20,
            save_path=args.save_plot,
        )

    if args.render:
        if not args.config or not args.checkpoint:
            print("ERROR: --render requires --config and --checkpoint")
            sys.exit(1)

        from agents.ippo_agent import IPPOAgent
        from agents.maddpg_agent import MADDPGAgent
        from envs.env_registry import make_env
        import importlib

        base_cfg = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
        exp_cfg  = OmegaConf.load(args.config)
        cfg      = OmegaConf.merge(base_cfg, exp_cfg)

        # Build a render-mode env using mpe2
        mod = importlib.import_module(f"mpe2.{cfg.env.name}")
        raw_env = mod.env(
            max_cycles=cfg.env.max_cycles,
            continuous_actions=cfg.env.continuous_actions,
            render_mode="human",
        )
        from envs.env_wrapper import MARLEnvWrapper
        env = MARLEnvWrapper(raw_env)

        name = cfg.algorithm.name.lower()
        if name == "ippo":
            agent = IPPOAgent(env, cfg)
        else:
            agent = MADDPGAgent(env, cfg)

        agent.load(Path(args.checkpoint))
        viz = Visualizer(env, agent)
        viz.render_episode(seed=args.seed)


if __name__ == "__main__":
    main()

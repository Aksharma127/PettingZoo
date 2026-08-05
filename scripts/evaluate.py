from __future__ import annotations

import argparse
import sys
from pathlib import Path

from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.factory import make_agent
from envs.env_registry import make_env
from evaluation.evaluator import Evaluator


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a saved MARL checkpoint.")
    p.add_argument("--config",     required=True, help="Path to the experiment YAML config.")
    p.add_argument("--checkpoint", required=True, help="Checkpoint directory (e.g. runs/.../best).")
    p.add_argument("--n_episodes", type=int, default=20)
    return p.parse_args()


def main() -> None:
    args      = _parse_args()
    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    base = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
    exp  = OmegaConf.load(args.config)
    cfg  = OmegaConf.merge(base, exp)

    env   = make_env(cfg)
    agent = make_agent(env, cfg)

    print(f"Loading checkpoint: {ckpt_path}")
    agent.load(ckpt_path)

    results = Evaluator(env, agent, cfg).evaluate_verbose(n_episodes=args.n_episodes)

    sep = "=" * 50
    print(f"\n{sep}")
    print(f"  Evaluation — {args.n_episodes} episodes")
    print(sep)
    print(f"  Mean return: {results['mean_return']:.4f}")
    print("\n  Per-agent:")
    for agent_id, ret in results["per_agent_returns"].items():
        print(f"    {agent_id:<20s}  {ret:.4f}")
    print(f"\n  Episode returns: {[f'{r:.3f}' for r in results['episode_returns']]}")
    print(f"{sep}\n")


if __name__ == "__main__":
    main()

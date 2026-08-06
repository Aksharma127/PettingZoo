from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agents.factory import make_agent
from envs.env_registry import make_env
from training.logger import Logger
from training.runner import Runner


def _resolve_config(raw: str) -> Path:
    path = Path(raw).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    if path.suffix not in {".yaml", ".yml"}:
        raise ValueError(f"Expected a YAML config file, got suffix {path.suffix!r} in: {path}")
    return path


def _set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train IPPO or MADDPG on a PettingZoo MPE environment."
    )
    p.add_argument("--config", required=True, help="Path to YAML experiment config.")
    p.add_argument("overrides", nargs="*", help="OmegaConf dot-list overrides (key=value).")
    return p.parse_args()


def main() -> None:
    args        = _parse_args()
    config_path = _resolve_config(args.config)

    base = OmegaConf.load(Path(__file__).parents[1] / "configs" / "default.yaml")
    exp  = OmegaConf.load(config_path)
    cli  = OmegaConf.from_dotlist(args.overrides)
    cfg  = OmegaConf.merge(base, exp, cli)

    try:
        torch.device(cfg.training.device)
    except RuntimeError as exc:
        raise ValueError(f"Invalid device {cfg.training.device!r}: {exc}") from exc

    print(f"\n{'='*55}")
    print(f"  Algorithm : {cfg.algorithm.name.upper()}")
    print(f"  Env       : {cfg.env.name}")
    print(f"  Episodes  : {cfg.training.num_episodes}")
    print(f"  Device    : {cfg.training.device}")
    print(f"{'='*55}\n")

    _set_seeds(cfg.training.seed)

    env    = make_env(cfg)
    agent  = make_agent(env, cfg)
    logger = Logger(cfg)

    print(f"Env   : {env}")
    print(f"Agent : {agent}\n")

    try:
        Runner(env, agent, cfg, logger).run()
    except KeyboardInterrupt:
        print("\nInterrupted.")
        raise SystemExit(130)

    print("\nTraining complete!")
    print(f"  Checkpoints : {cfg.logging.log_dir}/checkpoints/")
    print(f"  Metrics CSV : {cfg.logging.log_dir}/metrics.csv")
    if cfg.logging.use_tensorboard:
        print(f"  TensorBoard : python -m tensorboard.main --logdir {cfg.logging.log_dir}")


if __name__ == "__main__":
    main()

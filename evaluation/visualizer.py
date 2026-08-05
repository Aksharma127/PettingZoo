"""
evaluation/visualizer.py
─────────────────────────
Visualisation utilities:
  • render_episode()    — render one episode using PettingZoo's built-in renderer
  • plot_reward_curves() — plot training curves from a logger CSV file
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np
import pandas as pd

from agents.base_agent import BaseAgent
from envs.env_wrapper import MARLEnvWrapper


class Visualizer:
    """
    Visualises trained policies and training progress.

    Args:
        env:   Wrapped MARL environment (rendered mode should be "human" or "rgb_array").
        agent: Trained agent whose policy will be rendered.
    """

    def __init__(self, env: MARLEnvWrapper, agent: BaseAgent) -> None:
        self.env   = env
        self.agent = agent

    def render_episode(
        self, seed: int = 0, max_steps: int = 200
    ) -> list[np.ndarray] | None:
        """
        Run and render one episode.

        If the environment was created with render_mode="rgb_array", frames
        are collected and returned. If render_mode="human", the window pops
        up automatically.

        Args:
            seed:      Episode seed.
            max_steps: Safety cap on episode length.

        Returns:
            List of RGB frames if render_mode="rgb_array", else None.
        """
        obs = self.env.reset(seed=seed)
        frames: list[np.ndarray] = []
        done  = False
        step  = 0

        while not done and step < max_steps:
            # Render before stepping
            try:
                frame = self.env.env.render()
                if isinstance(frame, np.ndarray):
                    frames.append(frame)
            except Exception:
                pass

            actions  = self.agent.select_actions(obs, explore=False)
            next_obs, _, terminations, truncations, _ = self.env.step(actions)
            dones    = {a: terminations[a] or truncations[a] for a in self.env.agents}
            done     = all(dones.values())
            obs      = next_obs
            step    += 1

        self.env.close()
        return frames if frames else None

    @staticmethod
    def plot_reward_curves(
        csv_paths: list[str | Path],
        labels: list[str] | None = None,
        smoothing: int = 20,
        save_path: str | Path | None = None,
    ) -> None:
        """
        Plot training / evaluation reward curves from logger CSV files.

        Args:
            csv_paths:  One or more paths to metrics.csv files.
            labels:     Legend labels (defaults to file parent directory names).
            smoothing:  Rolling mean window (0 = no smoothing).
            save_path:  If given, save the figure instead of showing it.
        """
        plt.style.use("dark_background")
        fig, (ax_train, ax_eval) = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("MARL Training Progress", fontsize=14, fontweight="bold")

        colours = plt.cm.tab10.colors  # type: ignore

        for i, path in enumerate(csv_paths):
            path = Path(path)
            label = (labels[i] if labels else path.parent.name)
            try:
                df_long = pd.read_csv(path)
            except FileNotFoundError:
                print(f"WARNING: {path} not found, skipping.")
                continue

            # Pivot long-format → wide-format for easy column access
            df = df_long.pivot_table(
                index="episode", columns="metric", values="value", aggfunc="last"
            ).reset_index()

            colour = colours[i % len(colours)]

            # Training return
            if "train/episode_return" in df.columns:
                y = df["train/episode_return"].dropna().values
                x = df["episode"].dropna().values[:len(y)]
                if smoothing > 1:
                    y_smooth = np.convolve(y, np.ones(smoothing) / smoothing, mode="valid")
                    x_smooth = x[:len(y_smooth)]
                    ax_train.plot(x_smooth, y_smooth, label=label, color=colour, linewidth=2)
                    ax_train.fill_between(x_smooth, y_smooth - y_smooth.std(), y_smooth + y_smooth.std(), alpha=0.15, color=colour)
                else:
                    ax_train.plot(x, y, label=label, color=colour, linewidth=1.5)

            # Eval return
            if "eval/mean_return" in df.columns:
                eval_rows = df["eval/mean_return"].dropna()
                ax_eval.plot(
                    df.loc[eval_rows.index, "episode"].values,
                    eval_rows.values,
                    label=label, color=colour, linewidth=2, marker="o", markersize=4,
                )

        for ax, title in [(ax_train, "Train Episode Return"), (ax_eval, "Eval Mean Return")]:
            ax.set_xlabel("Episode")
            ax.set_ylabel("Mean Return")
            ax.set_title(title, fontweight="bold")
            ax.legend(framealpha=0.3)
            ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
            ax.grid(alpha=0.2)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved figure to {save_path}")
        else:
            plt.show()

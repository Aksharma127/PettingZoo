from __future__ import annotations

import csv
import re
import time
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False

try:
    from rich.console import Console
    from rich.table import Table
    _RICH_AVAILABLE = True
    _console = Console()
except ImportError:
    _RICH_AVAILABLE = False

# Strip control characters and CSV-unsafe characters from metric names.
_UNSAFE_CHARS = re.compile(r'[\x00-\x1f\x7f,"\\\n\r]')


class Logger:
    """Training metrics logger: TensorBoard, CSV, and rich console output."""

    def __init__(self, cfg: DictConfig) -> None:
        log_dir = Path(cfg.logging.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)

        self.print_interval = cfg.logging.print_interval
        self._step = 0
        self._t0   = time.monotonic()

        self._writer: SummaryWriter | None = None
        if cfg.logging.use_tensorboard:
            if _TB_AVAILABLE:
                self._writer = SummaryWriter(log_dir=str(log_dir))
            else:
                _warn("TensorBoard not installed — skipping. Run: pip install tensorboard")

        self._csv_fh     = None
        self._csv_writer = None
        if cfg.logging.use_csv:
            csv_path = log_dir / "metrics.csv"
            try:
                self._csv_fh = open(csv_path, "w", newline="", encoding="utf-8")
            except PermissionError as exc:
                _warn(f"Cannot open {csv_path}: {exc}. CSV logging disabled.")

        OmegaConf.save(cfg, log_dir / "config.yaml")

    def log(self, metrics: dict[str, float], episode: int) -> None:
        self._step = episode

        if self._writer is not None:
            for k, v in metrics.items():
                self._writer.add_scalar(k, v, episode)

        if self._csv_fh is not None and not self._csv_fh.closed:
            if self._csv_writer is None:
                self._csv_writer = csv.writer(self._csv_fh)
                self._csv_writer.writerow(["episode", "elapsed_s", "metric", "value"])
            elapsed = f"{time.monotonic() - self._t0:.1f}"
            for k, v in metrics.items():
                self._csv_writer.writerow([episode, elapsed, _UNSAFE_CHARS.sub("_", k), f"{v:.6f}"])
            self._csv_fh.flush()

        if episode % self.print_interval == 0:
            self._print(metrics, episode)

    def _print(self, metrics: dict[str, float], episode: int) -> None:
        elapsed = time.monotonic() - self._t0
        if _RICH_AVAILABLE:
            table = Table(title=f"Episode {episode}  ({elapsed:.0f}s)", show_header=True)
            table.add_column("Metric", style="cyan")
            table.add_column("Value",  style="green")
            for k, v in sorted(metrics.items()):
                table.add_row(k, f"{v:.4f}")
            _console.print(table)
        else:
            row = "  ".join(f"{k}={v:.4f}" for k, v in sorted(metrics.items()))
            print(f"[ep {episode:>6}  {elapsed:5.0f}s]  {row}")

    def close(self) -> None:
        """Idempotent — safe to call multiple times."""
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        if self._csv_fh is not None and not self._csv_fh.closed:
            self._csv_fh.close()

    def __enter__(self) -> Logger:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _warn(msg: str) -> None:
    if _RICH_AVAILABLE:
        _console.print(f"[yellow]WARNING:[/yellow] {msg}")
    else:
        print(f"WARNING: {msg}", flush=True)

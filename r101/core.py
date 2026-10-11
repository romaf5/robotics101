"""Device choice, seeding, plot style and small utilities shared by every notebook."""
import os
import random
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # before torch: ops missing on MPS fall back to CPU

import matplotlib as mpl
import numpy as np
import torch

__all__ = ["FAST", "PALETTE", "INK", "INK2", "MUTED", "GRID", "AXIS", "pick_device", "seed_everything",
           "scaled", "use_style", "smooth", "plot_runs", "finish", "Timer"]

FAST = os.environ.get("R101_FAST", "0") == "1"  # tests set this to shrink every training loop

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"


def pick_device(prefer=None):
    """cuda, else mps, else cpu. `prefer` or the R101_DEVICE environment variable overrides the choice."""
    name = prefer or os.environ.get("R101_DEVICE")
    available = {"cuda": torch.cuda.is_available(), "mps": torch.backends.mps.is_available(), "cpu": True}
    if name:
        dev = torch.device(name)
        if not available.get(dev.type, False):
            raise RuntimeError(f"device {name!r} was requested but {dev.type} is not available here")
        return dev
    return torch.device(next(k for k in ("cuda", "mps", "cpu") if available[k]))


def seed_everything(seed=0):
    """Seed Python, NumPy and torch."""
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def scaled(n, fast=None):
    """`n` normally; in FAST mode `fast` (default n // 20, at least 1)."""
    if not FAST:
        return n
    return fast if fast is not None else max(1, n // 20)


def use_style():
    """One consistent look for every figure in the notebooks."""
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
        "axes.axisbelow": True,
        "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.titlecolor": INK, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "lines.linewidth": 2.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.fontsize": 9,
        "figure.dpi": 100, "font.size": 10, "font.family": "sans-serif",
    })


def smooth(x, k=10):
    '''Trailing moving average that keeps the array length (early values use a shorter window).'''
    x = np.asarray(x, dtype=float)
    if k <= 1 or len(x) == 0:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    idx = np.arange(1, len(x) + 1)
    lo = np.maximum(0, idx - k)
    return (c[idx] - c[lo]) / (idx - lo)


def plot_runs(ax, runs, label=None, color=None, k=1, x=None):
    '''Plot the mean of several runs with a ±1 std band. `runs`: list of 1-D arrays (one per seed).'''
    n = min(len(r) for r in runs)
    arr = np.stack([smooth(np.asarray(r[:n], dtype=float), k) for r in runs])
    mu, sd = arr.mean(0), arr.std(0)
    xs = np.arange(n) if x is None else np.asarray(x[:n])
    line, = ax.plot(xs, mu, label=label, color=color)
    if len(runs) > 1:
        ax.fill_between(xs, mu - sd, mu + sd, color=line.get_color(), alpha=0.12, linewidth=0)
    return line


def finish(ax, title=None, xlabel=None, ylabel=None, legend=True):
    """Apply title and axis labels, and draw a legend if any line has a label."""
    if title: ax.set_title(title)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    if legend and ax.get_legend_handles_labels()[0]:
        ax.legend()


class Timer:
    """Context manager that prints how long its block took."""
    def __init__(self, name=""): self.name = name
    def __enter__(self): self.t = time.time(); return self
    def __exit__(self, *a): print(f"[{self.name}] {time.time() - self.t:.1f}s")

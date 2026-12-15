"""
What every notebook in the course starts from.

Importing this module applies the chart style, so every figure has the same
look: black ground, a green ramp, and one bright accent for the subject of the
chart. The helpers below are the few lines each notebook would otherwise
repeat in its Setup cell.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

__all__ = ["GREEN", "SAGE", "PALE", "MOSS", "PY", "gpus", "work_in", "load"]

# The accent, then three greens from light to dark.
GREEN, SAGE, PALE, MOSS = "#CEEB13", "#99AE88", "#CCD6C4", "#738564"
_SLATE, _CLOUD, _CEMENT, _GOLD = "#7799B6", "#C3D6E7", "#E4E2E0", "#ECAC45"

# This environment's Python. A notebook runs a script with `!{PY} script.py`,
# which works whether or not the environment's bin folder is on PATH.
PY = sys.executable

plt.rcParams.update({
    "figure.facecolor": "black", "axes.facecolor": "black", "savefig.facecolor": "black",
    "text.color": "white", "axes.labelcolor": "white", "axes.titlecolor": "white",
    "axes.edgecolor": SAGE, "xtick.color": PALE, "ytick.color": PALE,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "legend.frameon": False, "figure.dpi": 130,
    "axes.prop_cycle": plt.cycler(color=[PALE, SAGE, MOSS, _SLATE, _CLOUD, _CEMENT, GREEN, _GOLD]),
})


def gpus(at_least=1):
    """Count the GPUs, say what they are, and stop early if there are too few."""
    count = torch.cuda.device_count()
    assert count >= at_least, f"this notebook needs at least {at_least} GPUs, found {count}"
    print(f"{count} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
    return count


def work_in(folder):
    """Make a module's script folder the working directory, so `!` commands find the scripts."""
    if not Path.cwd().as_posix().endswith(folder):
        os.chdir(folder)
    os.environ["OMP_NUM_THREADS"] = "1"


def load(name):
    """Read the JSON result a script wrote next to itself."""
    with open(f"{name}.json") as f:
        return json.load(f)

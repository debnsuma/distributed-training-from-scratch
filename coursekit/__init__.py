"""
What every notebook in the course starts from.

Importing this module applies the chart style, so every figure has the same
look as the course's diagrams: white paper, navy ink, a handwriting face, a
blue ramp, and amber for whatever the chart is about. The helpers below are
the few lines each notebook would otherwise repeat in its Setup cell.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib import font_manager

__all__ = ["ACCENT", "DARK", "MID", "LIGHT", "INK", "PY", "gpus", "work_in", "load"]

# Amber for the subject of a chart, then three blues from dark to light.
ACCENT, DARK, MID, LIGHT = "#FFB703", "#2F5D8A", "#7FB7D9", "#CDE7F0"
INK, PAPER = "#1F2A44", "#FFFFFF"
_STEEL, _CORAL, _TEAL, _SLATE = "#4F86B5", "#E76F51", "#2A9D8F", "#55627D"

# This environment's Python. A notebook runs a script with `!{PY} script.py`,
# which works whether or not the environment's bin folder is on PATH.
PY = sys.executable

# Kalam, the handwriting face of the diagrams, ships inside this package (OFL).
for _face in sorted((Path(__file__).parent / "fonts").glob("*.ttf")):
    font_manager.fontManager.addfont(str(_face))

plt.rcParams.update({
    "figure.facecolor": PAPER, "axes.facecolor": PAPER, "savefig.facecolor": PAPER,
    "text.color": INK, "axes.labelcolor": INK, "axes.titlecolor": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.6,
    "axes.titleweight": "bold", "axes.titlelocation": "left",
    "font.family": ["Kalam", "DejaVu Sans"], "font.size": 12, "axes.titlesize": 15,
    "lines.linewidth": 2.4, "lines.markersize": 7,
    "patch.edgecolor": INK, "patch.force_edgecolor": True, "patch.linewidth": 1.4,
    "legend.frameon": False, "figure.dpi": 110,
    "axes.prop_cycle": plt.cycler(color=[DARK, MID, ACCENT, _CORAL, _TEAL, _STEEL, _SLATE, LIGHT]),
})

# Draw charts at twice the pixel density, so they stay sharp on a dense screen and in print.
try:
    from matplotlib_inline.backend_inline import set_matplotlib_formats
    set_matplotlib_formats("retina")
except Exception:                                    # not running inside a notebook
    pass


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

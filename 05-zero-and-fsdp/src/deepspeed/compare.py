"""Put the result of every finished run side by side. usage: compare.py"""
import json
from pathlib import Path

import pandas as pd

runs = [json.loads(Path(f"{name}.json").read_text())
        for name in ("zero0", "zero1", "zero2", "zero3") if Path(f"{name}.json").exists()]
table = pd.DataFrame(runs).set_index("config")
base = table.iloc[0]

report = pd.DataFrame({
    "stage": table.stage,
    "peak GB per GPU": table.peak_gb.round(1),
    "memory saved": (1 - table.peak_gb / base.peak_gb).map("{:.0%}".format),
    "ms per step": table.step_ms.round(0).astype(int),
    "tokens per second": table.tokens_per_s.round(0).astype(int),
    "speed against stage 0": (table.tokens_per_s / base.tokens_per_s).map("{:.2f}x".format),
    "final loss": table.losses.map(lambda losses: round(losses[-1], 3)),
})

print(f"{base.params / 1e9:.2f}B parameters on {base.gpus} GPUs\n")
print(report.to_string())

leanest, quickest = table.peak_gb.idxmin(), table.step_ms.idxmin()
spread = report["final loss"].max() - report["final loss"].min()
print(f"\nLeast memory: {leanest}, {table.peak_gb[leanest]:.1f} GB per GPU")
print(f"Shortest step: {quickest}, {table.step_ms[quickest]:.0f} ms")
print(f"Final loss differs by at most {spread:.3f} across the stages")

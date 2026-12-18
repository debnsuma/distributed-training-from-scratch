"""Print the timetable of a pipeline: which stage does what at each tick.

usage: schedule.py 4 8        (4 stages, 8 microbatches)
"""
import sys

import pp

stages, microbatches = int(sys.argv[1]), int(sys.argv[2])
result = {"stages": stages, "microbatches": microbatches}

for schedule in (pp.FILL_DRAIN, pp.ONE_F_ONE_B):
    rows = pp.timetable(schedule, stages, microbatches)
    held = [pp.most_held(row) for row in rows]
    result[schedule] = {"rows": rows, "ticks": len(rows[0]), "idle": pp.idle_share(rows), "held": held}

    print(f"{schedule}: {stages} stages, {microbatches} microbatches")
    for s, row in enumerate(rows):
        print(f"  stage {s} | " + " ".join(f"{cell or '.':>3}" for cell in row))
    print(f"  {len(rows[0])} ticks, idle {pp.idle_share(rows):.0%} of the time, "
          f"most microbatches held at once per stage: {held}\n")

formula = (stages - 1) / (microbatches + stages - 1)
print(f"the formula (stages - 1) / (microbatches + stages - 1) gives {formula:.0%}")
pp.save(f"schedule-{stages}-{microbatches}", result | {"formula": formula}, "")

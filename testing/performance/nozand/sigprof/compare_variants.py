#!/usr/bin/env python3
"""Compare the SIGMA-loop timings of the ``bandedmatmat`` variants.

Reads the ``*.MASTER`` / ``*.Worker0`` timing files that ``nozand`` writes (with
``print_timings = True``) from one save directory per variant, and prints the
phase timings side by side with the savings.

Usage
    python compare_variants.py runs/TDT_C152_orig_save runs/TDT_C152_auto_save \
                              runs/TDT_C152_bw_save
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from report import merge_blocks, parse_timing_file, per_step_ms, phase_table

PHASES = ("Commutator for sigma", "Sigma EOM", "Initial Matrix Multiplication",
          "Barrier 3 wait", "Broadcast System at ts")


def load(directory):
    """Pooled master and worker phases for one save directory."""
    directory = pathlib.Path(directory)
    master = next(directory.glob("*.MASTER"))
    master_pooled = merge_blocks(parse_timing_file(master))
    worker_file = next(directory.glob("*.Worker0"), None)
    worker_pooled = (merge_blocks(parse_timing_file(worker_file))
                     if worker_file else {})
    return master_pooled, worker_pooled, master.name.split(".")[0]


def phase_stats(pooled, name):
    """``(median, total)`` in milliseconds for one phase label."""
    vals = np.asarray(pooled.get(name, []), dtype=float)
    if vals.size == 0:
        return np.nan, 0.0
    return float(np.median(vals) * 1e3), float(vals.sum() * 1e3)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 2:
        print(__doc__)
        return 1

    rows = []
    for directory in argv:
        master, worker, name = load(directory)
        steps = master.get("Main Loop", [])
        entry = {"name": pathlib.Path(directory).name, "steps": len(steps),
                 "step_ms": per_step_ms(master),
                 "loop_ms": float(np.sum(steps) * 1e3),
                 "worker_step_ms": per_step_ms(worker) if worker else np.nan}
        for phase in PHASES:
            entry[phase] = phase_stats(master, phase)[0]
        rows.append(entry)

    ref = rows[0]
    print(f"master step: {ref['step_ms']:.2f} ms in the reference run, "
          f"{ref['steps']} steps")
    print(f"\n{'phase (ms, median)':<32}"
          + "".join(f"{r['name'].replace('TDT_C152_', ''):>12}" for r in rows)
          + f"{'saved':>10}{'gain':>8}")
    for phase in ("step wall",) + PHASES:
        key = "step_ms" if phase == "step wall" else phase
        values = [r[key] for r in rows]
        saved = values[0] - values[-1]
        gain = values[0] / values[-1] if values[-1] else np.nan
        cells = "".join(f"{v:>12.3f}" for v in values)
        print(f"{phase:<32}{cells}{saved:>10.3f}{gain:>7.2f}x")

    print(f"\n{'worker step (ms)':<32}"
          + "".join(f"{r['worker_step_ms']:>12.3f}" for r in rows))
    print(f"{'full loop (s)':<32}"
          + "".join(f"{r['loop_ms'] / 1e3:>12.3f}" for r in rows))
    print(f"{'steps simulated':<32}"
          + "".join(f"{r['steps']:>12d}" for r in rows))

    for row in rows[1:]:
        saved = row["steps"] * (ref["step_ms"] - row["step_ms"])
        print(f"\n  {row['name']}: {ref['loop_ms'] / 1e3:.2f} s -> "
              f"{row['loop_ms'] / 1e3:.2f} s of loop wall time "
              f"({saved / 1e3:.2f} s saved on this window, "
              f"{row['loop_ms'] / ref['loop_ms']:.2f}x)")
        print(f"    per step: {ref['step_ms']:.2f} -> {row['step_ms']:.2f} ms "
              f"({(ref['step_ms'] - row['step_ms']) / ref['step_ms']:.0%} less)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

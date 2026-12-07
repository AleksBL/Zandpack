#!/usr/bin/env python3
"""Turn ``nozand``'s TimeBot output into a profile of the SIGMA main loop.

``nozand`` writes one timing block per *step* into ``<name>_save/<name>.MASTER``
(the master/SIGMA process) and ``<name>.WORKER*`` (the psi/omega workers) when
``print_timings`` is on in ``Initial.py``.  A block holds, for every phase label,
the durations of that phase measured inside the block, i.e. ``RK_N`` samples per
phase per step.

What this script does
---------------------
* Parses every ``*_save/*.MASTER`` (and ``.WORKER*``) under the given roots.
* Drops the **first block**: it carries the numba JIT compilation and the
  first-touch of every array, which is a one-off start-up cost, not loop cost.
* Aggregates per phase: number of samples, median, mean, total, and the share of
  the total wall time that the master spent in the main loop.
* Cross-checks the parse: the phase totals must add up to the recorded
  "Main Loop" total, otherwise the labelling is being misread.
* Writes a table (stdout + ``sigma_profile.txt``) and a figure
  (``sigma_profile_<tag>.png``).
* Optionally ranks a ``cProfile`` dump of the master (``--prof``), which gives
  function-level detail the phase labels cannot: it attributes time to
  ``np.matmul``, ``geometry`` copies, MPI calls, and so on.

Phases are grouped so the table answers "where does the sigma loop go", not
"what are the twenty labels":

    sigma math      Commutator for sigma, Sigma EOM
    PI / currents   Calculate PI, Calculate Currents
    stage input     Initial Matrix Multiplication, System creation at ts
    MPI sync        Broadcast System, Barrier 3 wait, Broadcast Deltas,
                    Assemble global Psi, Collect Error, Calculate Error,
                    Broadcast Succes or Failure
    bookkeeping     Update Stepsize, Save State, Update Sigma,
                    Intermediate Save, Full Save, Print out

Usage
    python report.py                      # scan ./runs and ./chain_run
    python report.py --roots runs chain_run --prof runs/c152_prof.out
"""

from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PHASE_RE = re.compile(
    r"^(?P<name>.+?)\s+timed\s+(?P<count>\d+)\s+times:\s*(?P<vals>[-\d.eE+\s]*?)\s*sec\s*$")

GROUPS = {
    "sigma math (commutator)": ["Commutator for sigma", "Sigma EOM"],
    "PI / currents": ["Calculate PI", "Calculate Currents"],
    "stage input (MM, Ht)": ["Initial Matrix Multiplication", "System creation at ts"],
    "MPI sync / waits": ["Broadcast System at ts", "Barrier 3 wait", "Broadcast Deltas",
                         "Assemble global Psi", "Collect Error", "Calculate Error",
                         "Broadcast Succes or Failure", "Recieve System at ts",
                         "Barrier 3 waittime", "Recieve Delta and assign HSig",
                         "Send local Psi, recieve Global Psi, conjugate",
                         "Send local error and recieve Succes/Failure"],
    "bookkeeping / I/O": ["Update Stepsize", "Save State", "Update Sigma",
                          "Intermediate Save", "Full Save", "Print out"],
}

GROUP_OF = {phase: group for group, phases in GROUPS.items() for phase in phases}
OTHER = "other phases"


def parse_timing_file(path):
    """List of blocks; each block maps phase label -> list of durations."""
    blocks, current = [], {}
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            match = PHASE_RE.match(line.rstrip("\n"))
            if match:
                vals = [float(v) for v in match.group("vals").split()]
                current.setdefault(match.group("name").strip(), []).extend(vals)
                continue
            if not line.strip() and current:
                blocks.append(current)
                current = {}
    if current:
        blocks.append(current)
    return blocks


def merge_blocks(blocks, skip_first=True):
    """Pool durations over blocks.  ``Main Loop`` is kept for normalisation."""
    pooled = {}
    for block in blocks[1:] if skip_first else blocks:
        for name, vals in block.items():
            pooled.setdefault(name, []).extend(vals)
    return pooled


def main_loop_total(pooled):
    loop = pooled.get("Main Loop", [])
    return float(np.sum(loop)) if loop else float("nan")


def phase_table(pooled):
    """Per-phase and per-group statistics, largest total first."""
    loop_total = main_loop_total(pooled)
    per_phase = []
    for name, vals in pooled.items():
        if name == "Main Loop" or not vals:
            continue
        vals = np.asarray(vals, dtype=float)
        per_phase.append({
            "phase": name,
            "group": GROUP_OF.get(name, OTHER),
            "n": vals.size,
            "median": float(np.median(vals)),
            "mean": float(vals.mean()),
            "total": float(vals.sum()),
            "share": float(vals.sum() / loop_total) if loop_total else np.nan,
        })
    per_phase.sort(key=lambda r: r["total"], reverse=True)

    per_group = {}
    for row in per_phase:
        agg = per_group.setdefault(row["group"], {"total": 0.0, "n": 0, "samples": []})
        agg["total"] += row["total"]
        agg["n"] += 1
    for group, agg in per_group.items():
        agg["share"] = agg["total"] / loop_total if loop_total else np.nan
    return per_phase, per_group, loop_total


def print_table(tag, per_phase, per_group, loop_total, pooled):
    """Human-readable breakdown with the parse cross-checks."""
    print(f"\n=== {tag} ===")
    n_steps = len(pooled.get("Main Loop", []))
    print(f"blocks pooled: {n_steps} steps, main loop total {loop_total * 1e3:.1f} ms, "
          f"{loop_total / max(n_steps, 1) * 1e3:.2f} ms/step")

    total_phases = sum(r["total"] for r in per_phase)
    print(f"parse check: phase totals = {total_phases / loop_total:.1%} of the "
          "'Main Loop' total (100 % means the labels partition the loop)")
    if n_steps:
        print(f"per phase sample count: RK stages per step = "
              f"{max((r['n'] for r in per_phase), default=0) // max(n_steps, 1)}")

    print("\n  grouped")
    print(f"  {'group':<26} {'ms total':>10} {'% of loop':>10}")
    for group, agg in sorted(per_group.items(), key=lambda kv: -kv[1]["total"]):
        print(f"  {group:<26} {agg['total'] * 1e3:>10.2f} {agg['share']:>9.1%}")

    print("\n  per phase")
    print(f"  {'phase':<34} {'n':>4} {'median ms':>10} {'total ms':>10} {'% loop':>8}")
    for row in per_phase:
        print(f"  {row['phase']:<34} {row['n']:>4} {row['median'] * 1e3:>10.3f} "
              f"{row['total'] * 1e3:>10.2f} {row['share']:>7.1%}")


def per_step_ms(pooled):
    """Wall time per step from the ``Main Loop`` label."""
    loop = pooled.get("Main Loop", [])
    return float(np.sum(loop) / max(len(loop), 1) * 1e3) if loop else float("nan")


def print_worker_compare(tag, master_pooled, worker_path):
    """Master (SIGMA) vs worker (psi/omega) per step: who actually limits?

    The master's ``Barrier 3 wait`` is time it spends waiting for the workers,
    so if the worker's step is longer than the master's, the loop as a whole is
    limited by the *workers*, and shaving the master's arithmetic cannot help.
    """
    if not os.path.exists(worker_path):
        return
    worker = merge_blocks(parse_timing_file(worker_path))
    if "Main Loop" not in worker:
        return
    m, w = per_step_ms(master_pooled), per_step_ms(worker)
    print(f"\n  master vs worker per step: {m:.2f} ms vs {w:.2f} ms "
          f"({w / m:.2f}x)")
    per_phase, per_group, _ = phase_table(worker)
    print("  worker: top phases")
    for row in per_phase[:5]:
        print(f"    {row['phase']:<40} {row['median'] * 1e3:>8.3f} ms median")


def plot_profile(results, outpath):
    """Two panels: per-phase medians and per-group shares, one series per system."""
    results = sorted(results, key=lambda item: item[0])       # small -> large
    n = len(results)
    fig, (ax_phase, ax_group) = plt.subplots(
        1, 2, figsize=(13.5, 9.0), gridspec_kw={"width_ratios": [1.6, 1.0]})

    per_phase_ref = phase_table(results[-1][1][0])[0]
    phases = [r["phase"] for r in per_phase_ref][::-1]        # largest on top
    groups = list(GROUPS) + [OTHER]

    width = 0.8 / n
    offsets = (np.arange(n) - (n - 1) / 2) * width

    ys = np.arange(len(phases))
    for k, (tag, (pooled, _, _)) in enumerate(results):
        row = {r["phase"]: r for r in phase_table(pooled)[0]}
        vals = [row[p]["median"] * 1e3 if p in row else 0.0 for p in phases]
        ax_phase.barh(ys + offsets[k], vals, height=width, label=tag)
    ax_phase.set_yticks(ys)
    ax_phase.set_yticklabels([p.replace(" timed", "") for p in phases], fontsize=9)
    ax_phase.set_xscale("log")
    ax_phase.set_xlabel("median time per call [ms]  (log scale)")
    ax_phase.set_title("SIGMA main loop: per-phase cost of the master rank\n"
                       "(first step of each run dropped: JIT / first touch)",
                       fontsize=10)
    ax_phase.grid(axis="x", which="both", alpha=0.25)
    ax_phase.legend(fontsize=8, title="system (device sites)", title_fontsize=8,
                    loc="lower right")

    ys_g = np.arange(len(groups))
    for k, (tag, (pooled, _, _)) in enumerate(results):
        per_group = phase_table(pooled)[1]
        vals = [per_group[g]["share"] * 100 if g in per_group else 0.0
                for g in groups]
        ax_group.barh(ys_g + offsets[k], vals, height=width, label=tag)
    ax_group.set_yticks(ys_g)
    ax_group.set_yticklabels(groups, fontsize=9)
    ax_group.set_xlabel("share of the master's main-loop wall time [%]")
    ax_group.set_title("Where the loop time goes", fontsize=10)
    ax_group.grid(axis="x", alpha=0.25)
    ax_group.set_xlim(0, 100)

    fig.suptitle("nozand SIGMA loop profile  (built-in TimeBot phase timings, "
                 "3 MPI ranks)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(outpath, dpi=150)
    print(f"\nfigure written: {outpath}")


def print_profile(path, limit=25):
    """Rank a cProfile dump of the master: cumulative and self time."""
    import pstats
    stats = pstats.Stats(path)
    print(f"\n=== cProfile of the master rank: {path} ===")
    print("\n  top by cumulative time")
    stats.sort_stats("cumulative").print_stats(limit)
    print("\n  top by self time (tottime)")
    stats.sort_stats("tottime").print_stats(limit)
    return stats


def collect(roots):
    """Gather every timing file under the given roots, keyed by system name."""
    found = {}
    for root in roots:
        for path in glob.glob(os.path.join(root, "**", "*.MASTER"), recursive=True):
            tag = os.path.basename(path).replace(".MASTER", "")
            found[tag] = path
    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--roots", nargs="+", default=["runs", "chain_run"],
                        help="directories to scan for *.MASTER timing files")
    parser.add_argument("--out", default="sigma_profile.txt",
                        help="text report path")
    parser.add_argument("--figure", default=None,
                        help="figure path (default sigma_profile_<n>sys.png)")
    parser.add_argument("--prof", default=None, help="cProfile dump to rank")
    parser.add_argument("--keep-first", action="store_true",
                        help="keep the first block (JIT warm-up included)")
    args = parser.parse_args(argv)

    files = collect(args.roots)
    if not files:
        print("no *.MASTER timing files found under: " + ", ".join(args.roots))
        return 1

    results, lines = [], []
    for tag in sorted(files):
        blocks = parse_timing_file(files[tag])
        pooled = merge_blocks(blocks, skip_first=not args.keep_first)
        if "Main Loop" not in pooled:
            print(f"skip {tag}: no 'Main Loop' label ({len(blocks)} blocks)")
            continue
        per_phase, per_group, loop_total = phase_table(pooled)
        results.append((tag, (pooled, per_phase, per_group)))
        print_table(tag, per_phase, per_group, loop_total, pooled)
        print_worker_compare(tag, pooled,
                             os.path.join(os.path.dirname(files[tag]),
                                          tag + ".Worker0"))
        lines.append(f"{tag}: {loop_total / max(len(pooled['Main Loop']), 1) * 1e3:.2f} ms/step")

    if results:
        out = args.figure or f"sigma_profile_{len(results)}sys.png"
        plot_profile(results, out)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"summary written: {args.out}")

    if args.prof:
        print_profile(args.prof)
    return 0


if __name__ == "__main__":
    sys.exit(main())

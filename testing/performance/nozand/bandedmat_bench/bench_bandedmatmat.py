#!/usr/bin/env python3
"""Benchmark ``better_banded_matmat.bandedmatmat`` against the package version.

Compared per ``(NO, band)`` case:

    numpy        np.matmul(M, K, out=out)                   -- the reference
    zandpack     Zandpack.banded_matrix_funcs.bandedmatmat   -- the original
    better       better_banded_matmat, band measured         (worst case use)
    better_bw    better_banded_matmat, band supplied         (recommended use)
    better_model same, autotune off                          (deterministic)
    band_sum     the diagonal-expansion kernel alone
    blocked      the slice-block kernel alone

Every kernel is validated against ``np.matmul`` on the same arrays *before* it is
timed: a speedup of a wrong answer is worthless, and the package version has a
real correctness hazard (it keeps only the lower half of the band), so the
asymmetric cases are in the sweep on purpose.

Method
------
* One sample is a block of many calls, the reported number is the median over
  samples, the warm-up call is excluded, and calls-per-sample adapt to
  ``--target-ms``; a case is skipped rather than measured when one call exceeds
  ``--max-call-s``.
* ``better`` and ``better_bw`` autotune on their first call per shape; the
  autotuned plan and its width are printed, so a surprising choice is visible.
* The dispatch is scored against the best kernel measured in each case, which is
  how much accuracy the plan choice actually has.

Usage
-----
    python bench_bandedmatmat.py                  # full sweep, ~1 minute
    python bench_bandedmatmat.py --quick           # smoke test
    python bench_bandedmatmat.py --sizes 150 300 --bands 1 10 30
    python bench_bandedmatmat.py --bands 2:12 12:2   # asymmetric bands

Outputs (``results/``): ``bench.csv``, ``bench.npz`` (compressed),
``speedup_heatmap.png``.
"""

from __future__ import annotations

import argparse
import csv
import pathlib
import sys
import time
import warnings

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))                    # better_banded_matmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from Zandpack.banded_matrix_funcs import bandedmatmat as zandpack_bandedmatmat
from better_banded_matmat import (bandedmatmat as better_bandedmatmat,
                                  banded_band_sum, banded_blocked, clear_cache,
                                  measure_band, plan_size)

RESULTS = HERE / "results"
KERNELS = ("numpy", "zandpack", "better", "better_bw", "better_model",
           "band_sum", "blocked")


# --------------------------------------------------------------------------- #
# Test systems
# --------------------------------------------------------------------------- #


def make_banded(no, lo, up, rng, dtype=np.complex128):
    """A ``(1, NO, NO)`` matrix with entries on the diagonals ``-lo .. up``."""
    mat = np.zeros((1, no, no), dtype=np.complex128)
    for d in range(-lo, up + 1):
        idx = np.arange(max(0, -d), min(no, no - d))
        mat[0, idx, idx + d] = (rng.standard_normal(idx.size)
                                + 1j * rng.standard_normal(idx.size))
    return mat.astype(dtype)


def make_case(no, lo, up, rng, dtype=np.complex128, nk=1):
    """Banded ``M``, dense ``K``, reference product, batched ``nk`` times."""
    M = np.repeat(make_banded(no, lo, up, rng, dtype), nk, axis=0)
    K = (rng.standard_normal((nk, no, no))
         + 1j * rng.standard_normal((nk, no, no))).astype(dtype)
    return M, K, np.matmul(M, K)


# --------------------------------------------------------------------------- #
# Timing and correctness
# --------------------------------------------------------------------------- #


def time_kernel(fn, target_s=0.015, min_samples=3, max_calls=64):
    """Median microseconds per call, with an adaptive number of calls per sample."""
    fn()                                                   # warm-up (also tunes)
    t0 = time.perf_counter()
    fn()
    single = max(time.perf_counter() - t0, 1e-7)
    n_calls = int(min(max(round(target_s / single), 1), max_calls))
    n_samples = min_samples + 2 if single * n_calls < 0.005 else min_samples
    samples = []
    for _ in range(n_samples):
        t0 = time.perf_counter()
        for _ in range(n_calls):
            fn()
        samples.append((time.perf_counter() - t0) / n_calls)
    return float(np.median(samples)) * 1e6, n_calls


def rel_error(res, ref):
    """Relative max-norm error (guarded against a zero reference)."""
    scale = float(np.abs(ref).max())
    return float(np.abs(res - ref).max() / (scale if scale else 1.0))


def kernel_list(M, K, out, near_dense, lo, up):
    """The kernels of one case as ``[(name, callable, tolerance), ...]``."""
    span = lo + up
    n_blocks = plan_size(M.shape[-1], lo, up)
    tol = 1e-12 if M.dtype == np.complex128 else 1e-5
    stats = {}

    kernels = [
        ("numpy", lambda: np.matmul(M, K, out=out), tol),
        ("zandpack", lambda: zandpack_bandedmatmat(M, K, out, 5, False), tol),
        ("better", lambda: better_bandedmatmat(M, K, out, 5, False,
                                               stats=stats.setdefault("auto", [])), tol),
        ("better_bw", lambda: better_bandedmatmat(M, K, out, 5, False, bw=(lo, up),
                                                  stats=stats.setdefault("bw", [])), tol),
        ("better_model", lambda: better_bandedmatmat(M, K, out, 5, False,
                                                     bw=(lo, up),
                                                     autotune_plans=False), tol),
    ]
    if span <= 60 and not near_dense:
        kernels.append(("band_sum", lambda: banded_band_sum(M, K, out, lo, up), tol))
    if not near_dense and n_blocks >= 2:
        kernels.append(("blocked",
                        lambda: banded_blocked(M, K, out, lo, up, n_blocks), tol))
    return kernels, stats


def run_case(no, lo, up, args, rng, dtype=np.complex128, nk=1):
    """Validate and time every applicable kernel on one ``(NO, band)`` case."""
    M, K, ref = make_case(no, lo, up, rng, dtype=dtype, nk=nk)
    out = np.zeros_like(M)
    near_dense = (lo + up) / no > 0.5
    lo_m, up_m = measure_band(M)
    kernels, stats = kernel_list(M, K, out, near_dense, lo_m, up_m)
    clear_cache()

    rows = []
    with warnings.catch_warnings():                        # the old NO // 0 case
        warnings.simplefilter("ignore")
        for name, fn, tol in kernels:
            fn()
            err = rel_error(out, ref)
            us, n_calls = time_kernel(fn, args.target_ms / 1e3)
            slow = us > args.max_call_s * 1e6
            plan = (stats.get("bw") or stats.get("auto") or [{}])[-1]
            rows.append(dict(
                no=no, lo=lo, up=up, kernel=name,
                us=np.nan if slow else us, err=err, ok=err <= tol,
                calls=n_calls, dtype=np.dtype(dtype).name, nk=nk,
                band_measured=f"{lo_m}/{up_m}", blocks=plan_size(M.shape[-1], lo_m, up_m),
                strategy=str(plan.get("strategy", "")), width=str(plan.get("width", "")),
                note="too slow to measure" if slow else ""))
    return rows


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def pivot(rows):
    """``{(NO, lo, up): {kernel: row}}``."""
    table = {}
    for row in rows:
        table.setdefault((row["no"], row["lo"], row["up"]), {})[row["kernel"]] = row
    return table


def print_table(rows, cases):
    """Per-case timings, speedup over the package version, and dispatch regret."""
    table = pivot(rows)
    print(f"{'NO':>5} {'band':>7} {'blk':>4}"
          + "".join(f"{name:>11}" for name in KERNELS)
          + f" {'z/bw':>6} {'regret':>7}  plan")
    regret = []
    for case in cases:
        entry = table.get(case)
        if not entry:
            continue
        cells = "".join(
            f"{entry[name]['us']:>11.1f}" if name in entry
            and np.isfinite(entry[name]["us"]) else f"{'-':>11}"
            for name in KERNELS)
        z = entry.get("zandpack", {}).get("us", np.nan)
        b = entry.get("better_bw", {}).get("us", np.nan)
        best = min((r["us"] for r in entry.values() if np.isfinite(r["us"])),
                   default=np.nan)
        ratio = z / b if np.isfinite(z) and np.isfinite(b) else np.nan
        reg = b / best if np.isfinite(b) and np.isfinite(best) else np.nan
        if np.isfinite(reg):
            regret.append(reg)
        plan = entry.get("better_bw", {})
        print(f"{case[0]:>5} {case[1]}-{case[2]:<5}{plan.get('blocks', 0):>4}"
              f"{cells} {ratio:>6.2f} {reg:>7.2f}"
              f"  {plan.get('strategy', '')}:{plan.get('width', '')}")
    if regret:
        print(f"\n  dispatch vs per-case oracle: median {np.median(regret):.2f}x,"
              f" worst {np.max(regret):.2f}x over {len(regret)} cases")


def print_summary(rows):
    """Headline speedups and any incorrect result."""
    table = pivot(rows)
    for column in ("better_bw", "better", "better_model"):
        ratios = []
        for entry in table.values():
            z = entry.get("zandpack", {}).get("us", np.nan)
            b = entry.get(column, {}).get("us", np.nan)
            if np.isfinite(z) and np.isfinite(b):
                ratios.append((z / b, entry[column]))
        if not ratios:
            continue
        values = np.array([r for r, _ in ratios])
        print(f"\n  speedup of {column!r} over 'zandpack' (1.0 = parity)")
        for ratio, row in sorted(ratios, key=lambda item: item[0])[:2]:
            print(f"    worst: {ratio:5.2f}x  NO={row['no']} band {row['lo']}-{row['up']}")
        for ratio, row in sorted(ratios, key=lambda item: -item[0])[:3]:
            print(f"    best : {ratio:5.2f}x  NO={row['no']} band {row['lo']}-{row['up']}")
        print(f"    median {np.median(values):.2f}x, geometric mean "
              f"{np.exp(np.mean(np.log(values))):.2f}x over {values.size} cases")

    bad = [row for row in rows if not row["ok"]]
    if bad:
        print("\n  INCORRECT RESULTS (relative error above tolerance)")
        for row in bad:
            print(f"    {row['kernel']:<12} NO={row['no']} band {row['lo']}-{row['up']}"
                  f" {row['dtype']} NK={row['nk']}  rel.err={row['err']:.2e}")
    else:
        print("\n  all kernels matched np.matmul within tolerance")


def save(rows):
    """CSV plus a compressed npz, so a later comparison needs no re-run."""
    RESULTS.mkdir(exist_ok=True)
    fields = ["no", "lo", "up", "kernel", "us", "err", "ok", "calls", "dtype",
              "nk", "band_measured", "blocks", "strategy", "width", "note"]
    with open(RESULTS / "bench.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})
    np.savez_compressed(
        RESULTS / "bench.npz",
        kernels=np.array(KERNELS),
        values=np.array([[r.get("no", 0), r.get("lo", 0), r.get("up", 0),
                          KERNELS.index(r["kernel"]), r["us"], r["err"]]
                         for r in rows], dtype=float))
    print(f"\n  written: {RESULTS/'bench.csv'}, {RESULTS/'bench.npz'}")


def plot(rows, cases):
    """Heatmap of the speedup over the package version, plus kernels at one NO."""
    RESULTS.mkdir(exist_ok=True)
    table = pivot(rows)
    sizes = sorted({case[0] for case in cases})
    bands = sorted({(case[1], case[2]) for case in cases})

    speed = np.full((len(sizes), len(bands)), np.nan)
    for i, no in enumerate(sizes):
        for j, band in enumerate(bands):
            entry = table.get((no, band[0], band[1]), {})
            z = entry.get("zandpack", {}).get("us", np.nan)
            b = entry.get("better_bw", {}).get("us", np.nan)
            if np.isfinite(z) and np.isfinite(b) and b > 0:
                speed[i, j] = z / b

    fig, (ax_map, ax_line) = plt.subplots(1, 2, figsize=(13, 5.4),
                                          gridspec_kw={"width_ratios": [1.15, 1]})
    finite = np.isfinite(speed)
    if finite.any():
        lim = max(np.max(np.abs(np.log10(speed[finite]))), 0.1)
        im = ax_map.imshow(np.log10(np.where(finite, speed, 1.0)), origin="lower",
                           aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        fig.colorbar(im, ax=ax_map,
                     label="log10( zandpack / better_bw )   >0: new is faster")
    ax_map.set_xticks(range(len(bands)))
    ax_map.set_xticklabels([f"{lo}-{up}" for lo, up in bands], fontsize=8)
    ax_map.set_yticks(range(len(sizes)))
    ax_map.set_yticklabels(sizes, fontsize=8)
    ax_map.set_xlabel("band (lower-upper diagonals)")
    ax_map.set_ylabel("NO")
    ax_map.set_title("speedup of better_banded_matmat over the package version\n"
                     "(red: new version faster, blue: package version faster)",
                     fontsize=10)

    focus = sizes[len(sizes) // 2] if sizes else None
    for name in KERNELS:
        xs, ys = [], []
        for lo, up in bands:
            row = table.get((focus, lo, up), {}).get(name)
            if row and np.isfinite(row["us"]):
                xs.append(max(up, lo))
                ys.append(row["us"])
        if xs:
            ax_line.plot(xs, ys, marker="o", ms=3, label=name)
    ax_line.set_xscale("symlog", linthresh=1)
    ax_line.set_yscale("log")
    ax_line.set_xlabel("half-bandwidth")
    ax_line.set_ylabel("time per call [us]")
    ax_line.set_title(f"kernels at NO={focus}", fontsize=10)
    ax_line.grid(alpha=0.3, which="both")
    ax_line.legend(fontsize=7)
    fig.tight_layout()
    path = RESULTS / "speedup_heatmap.png"
    fig.savefig(path, dpi=150)
    print(f"  figure: {path}")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def build_cases(sizes, bands):
    """``(NO, lo, up)`` triples; a band wider than the matrix is meaningless."""
    return [(no, lo, up) for no in sizes for lo, up in bands if lo + up < 2 * no]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", nargs="+", type=int,
                        default=[50, 100, 150, 300, 600, 1000])
    parser.add_argument("--bands", nargs="+",
                        default=["0", "1", "3", "10", "30", "100"],
                        help="symmetric half-bandwidths, or lo:up pairs")
    parser.add_argument("--target-ms", type=float, default=15.0)
    parser.add_argument("--max-call-s", type=float, default=0.30)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    if args.quick:
        args.sizes, args.bands = [50, 150], ["1", "10"]

    bands = []
    for item in args.bands:
        bands.append(tuple(int(v) for v in item.split(":")) if ":" in item
                     else (int(item), int(item)))

    cases = build_cases(args.sizes, bands)
    rng = np.random.default_rng(0)
    print(f"benchmarking {len(cases)} cases: NO={args.sizes}, bands={bands}")
    print("values are median microseconds per call\n")

    rows = []
    for no, lo, up in cases:
        rows.extend(run_case(no, lo, up, args, rng))

    print_table(rows, cases)
    print_summary(rows)

    print("\n  extra cases: asymmetric bands, complex64, batched (NK=2)")
    extra = []
    for no, lo, up, dtype, nk in [(120, 2, 12, np.complex128, 1),
                                  (120, 12, 2, np.complex128, 1),
                                  (150, 1, 1, np.complex64, 2),
                                  (150, 10, 10, np.complex128, 2)]:
        extra.extend(run_case(no, lo, up, args, rng, dtype=dtype, nk=nk))
    for row in extra:
        print(f"    {row['kernel']:<12} NO={row['no']:>4} band {row['lo']}-{row['up']}"
              f" {row['dtype']:<10} NK={row['nk']}  rel.err={row['err']:.2e}"
              f"  {'ok' if row['ok'] else 'WRONG'}")

    save(rows + extra)
    if not args.no_plot:
        plot(rows, cases)
    return 0


if __name__ == "__main__":
    sys.exit(main())

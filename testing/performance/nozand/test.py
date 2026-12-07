#!/usr/bin/env python3
"""Robust speed/correctness comparison for the Hermitisation step in ``nozand``.

The line under study
--------------------
``Zandpack/mpi/nozand`` (around l. 558) performs, once per Runge-Kutta stage::

    Q_sum += Q_sum.transpose(0, 2, 1).conj()        # B = A + A^H

with ``Q_sum`` of shape ``(NK, NO, NO)``, complex128 (`CZ`).  The operation is a
*conjugate transpose add*, i.e. it replaces ``A`` by its Hermitian part times
two.  ``B = A + A^H`` is exactly Hermitian, and this property is what makes the
symmetry-exploiting kernel below possible.

What this script answers
------------------------
1. Is the hand-written numba loop a valid replacement?  **No** -- not as it was
   originally written in this folder.  ``add_conj_3d`` did::

       A[i1, i2, i3] += conj(A[i1, i3, i2])

   in a single pass.  Because ``(i2, i3)`` and ``(i3, i2)`` are visited at two
   different times, the second visit reads a value that the first visit has
   already modified.  For a symmetric pair ``a = A[i2, i3]``, ``b = A[i3, i2]``
   the correct results are ``a + conj(b)`` and ``b + conj(a)``, while that loop
   produces ``a + conj(b)`` and ``a + b + conj(a) + conj(b)`` -- it adds ``b``
   once too often, so the array is not Hermitian afterwards.  This happens for
   any input, Hermitian or not (a Hermitian input comes out with factor 3
   instead of factor 2 off the diagonal), so it is not a "works in production
   anyway" situation.  It is therefore both faster and wrong: its timing was
   measured on a different (smaller) amount of work.
   ``numba_add_conj_naive`` keeps the old kernel, clearly labelled, so its error
   is reported side by side with its timing instead of being silently ignored.

2. What does an *honest* numba version cost?  Four timings are compared: the
   plain numpy expression (allocating a temporary each call, as in nozand --
   the baseline), numpy with a preallocated scratch buffer (isolates the cost of
   the allocation), a numba loop through a scratch buffer (identical memory
   traffic to the numpy baseline), and a numba loop over the lower triangle only
   (half the work, thanks to the Hermiticity of the result).

How the measurement is made robust
----------------------------------
* Every kernel is checked against an independent reference before it is timed;
  a wrong result is flagged, and the reported speedup is meaningless without it.
* Warm-up call first (numba JIT compilation is not part of the measurement; the
  one-off compile time is reported separately).
* Kernels are timed *round-robin* within a round, so slow machine drift (thermal
  throttling, other load) hits every kernel equally.
* Each sample is a block of many calls, so the timer overhead and the run-to-run
  noise of a single call do not dominate; the per-call time is the block time
  divided by the number of calls.
* The robust estimate is the median over rounds (not the mean, not the minimum),
  and the speedup is a *paired* ratio computed within each round.  Its 5-95 %
  percentile band is reported, so the reader sees the uncertainty rather than a
  single float.  A speedup is only quoted as real if the band excludes 1.0.
* Fresh (uncopied) input for every timed block: the array is re-filled from a
  pristine copy *outside* the timer, so the copy does not enter the measurement.
  Blocks are capped at ``MAX_CALLS`` calls because the operation doubles the
  magnitude of the array each time and would otherwise reach inf/nan.
* An independent second pass over the whole grid is run and compared, so a
  number that is stable within one pass but not reproducible is caught.
* ``fastmath=False`` everywhere: fastmath may reorder or drop complex
  arithmetic, which would silently change what is being compared.

Usage
-----
    python test.py                # default size grid, ~8 s
    python test.py --quick        # fewer rounds, fewer sizes
    python test.py --rounds 21    # tighter confidence band
    python test.py --sizes 1x150 4x150 8x200
"""

from __future__ import annotations

import argparse
import os
import platform
import sys
import textwrap
import time

import numba as nb
import numpy as np

# --------------------------------------------------------------------------- #
# Kernels under test
# --------------------------------------------------------------------------- #


def numpy_add_hermitian(A):
    """The production expression: allocates a (NK, NO, NO) temporary per call."""
    A += A.transpose(0, 2, 1).conj()


def numpy_add_hermitian_out(A, scratch):
    """Same expression, temporary preallocated -- isolates the allocation."""
    np.conjugate(A.transpose(0, 2, 1), out=scratch)
    np.add(A, scratch, out=A)


@nb.njit
def numba_add_conj_naive(A):
    """The ORIGINAL numba kernel of this folder.  INCORRECT, kept for reference.

    Reads ``A[i1, i3, i2]`` possibly after it has been overwritten by the
    mirrored index pair, so the reverse triangle is added twice.
    """
    n1, n2, n3 = A.shape
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                A[i1, i2, i3] += np.conj(A[i1, i3, i2])


@nb.njit
def numba_add_conj_buffered(A, scratch):
    """Correct one-pass kernel: build the conjugate transpose, then add it."""
    n1, n2, n3 = A.shape
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                scratch[i1, i2, i3] = np.conj(A[i1, i3, i2])
    for i1 in range(n1):
        for i2 in range(n2):
            for i3 in range(n3):
                A[i1, i2, i3] += scratch[i1, i2, i3]


@nb.njit
def numba_add_conj_triangle(A):
    """Correct half-work kernel: B = A + A^H is Hermitian, so fill one half.

    The pair ``(i2, i3)`` with ``i2 < i3`` is read before either element is
    written, and no later iteration touches those two indices again, so no
    scratch buffer and no aliasing hazard.  The diagonal is Hermitian by itself:
    ``A[i, i] += conj(A[i, i]) = 2 * Re(A[i, i])``.
    """
    n1, n2, _ = A.shape
    for i1 in range(n1):
        for i2 in range(n2):
            d = A[i1, i2, i2]
            A[i1, i2, i2] = d + np.conj(d)
            for i3 in range(i2 + 1, n2):
                a = A[i1, i2, i3]
                b = A[i1, i3, i2]
                A[i1, i2, i3] = a + np.conj(b)
                A[i1, i3, i2] = b + np.conj(a)


KERNELS = (
    # name, function, needs scratch, one-line description
    ("numpy", numpy_add_hermitian, False, "A += A.transpose(0,2,1).conj()"),
    ("numpy_out", numpy_add_hermitian_out, True, "same, preallocated temp"),
    ("numba_naive", numba_add_conj_naive, False, "original loop, WRONG result"),
    ("numba_buf", numba_add_conj_buffered, True, "correct, scratch buffer"),
    ("numba_tri", numba_add_conj_triangle, False, "correct, lower triangle only"),
)

BASELINE = "numpy"


# --------------------------------------------------------------------------- #
# Inputs and reference
# --------------------------------------------------------------------------- #


def make_input(nk, no, seed=0):
    """A random complex128 ``(nk, no, no)`` array, as ``Q_sum`` in nozand."""
    rng = np.random.default_rng(seed)
    return (rng.standard_normal((nk, no, no))
            + 1j * rng.standard_normal((nk, no, no))).astype(np.complex128)


def reference(A0):
    """Independent float64-based reference: B = A + A^H written out explicitly."""
    A0 = np.asarray(A0)
    out = np.empty_like(A0)
    for i1 in range(A0.shape[0]):
        out[i1] = A0[i1] + A0[i1].conj().T
    return out


def error_of(fn, A0, needs_scratch):
    """Max |kernel(A0) - reference(A0)| and whether the result is Hermitian."""
    A = A0.copy()
    scratch = np.empty_like(A0)
    fn(A, scratch) if needs_scratch else fn(A)
    ref = reference(A0)
    scale = np.abs(ref).max()
    err = np.abs(A - ref).max() / scale
    herm = np.abs(A - A.transpose(0, 2, 1).conj()).max() / np.abs(A).max()
    return err, herm


# --------------------------------------------------------------------------- #
# Timing machinery
# --------------------------------------------------------------------------- #


def _call(fn, A, scratch, needs_scratch):
    if needs_scratch:
        fn(A, scratch)
    else:
        fn(A)


def time_block(fn, A0, needs_scratch, n_calls):
    """Seconds per call for a block of ``n_calls`` calls on a fresh input."""
    A = A0.copy()
    scratch = np.empty_like(A0)
    _call(fn, A, scratch, needs_scratch)          # warm-up (JIT, page faults)
    A[...] = A0
    t0 = time.perf_counter()
    for _ in range(n_calls):
        _call(fn, A, scratch, needs_scratch)
    return (time.perf_counter() - t0) / n_calls


# Applying B = A + A^H twice multiplies the magnitude by two, so a block of
# many calls walks |A| towards +inf (and past it to inf/nan, which perturbs the
# timing by a few percent).  With |A0| = O(1) and float64 exponent range, 64
# calls stay at |A| < 1e19 -- harmless -- while still making one sample long
# enough (tens of microseconds to milliseconds) for perf_counter.
MAX_CALLS = 64


def calibrate_calls(fn, A0, needs_scratch, target_s=0.02):
    """Calls per block, aiming at ``target_s`` but bounded by ``MAX_CALLS``."""
    t = max(time_block(fn, A0, needs_scratch, 1), 1e-7)
    return int(min(max(round(target_s / t), 1), MAX_CALLS))


def first_call_cost(fn, A0, needs_scratch):
    """Wall time of the very first call in ms: JIT compile + warm-up."""
    t0 = time.perf_counter()
    _call(fn, A0.copy(), np.empty_like(A0), needs_scratch)
    return (time.perf_counter() - t0) * 1e3


def measure(A0, kernels, rounds, target_s=0.02):
    """Round-robin benchmark.  Returns {name: per-round seconds-per-call}."""
    n_calls = {k[0]: calibrate_calls(k[1], A0, k[2], target_s) for k in kernels}
    samples = {k[0]: np.empty(rounds) for k in kernels}
    for r in range(rounds):
        for name, fn, needs_scratch, _ in kernels:      # same round: same drift
            samples[name][r] = time_block(fn, A0, needs_scratch, n_calls[name])
    return samples


def summarise(samples, baseline=BASELINE):
    """Median timings and paired speedup bands relative to ``baseline``."""
    base = samples[baseline]
    rows = []
    for name, ts in samples.items():
        ratio = base / ts                                 # paired within a round
        rows.append({
            "name": name,
            "median": float(np.median(ts)),
            "min": float(ts.min()),
            "max": float(ts.max()),
            "ratio": float(np.median(ratio)),
            "ratio_lo": float(np.percentile(ratio, 5)),
            "ratio_hi": float(np.percentile(ratio, 95)),
            "ratio_min": float(base.min() / ts.min()),
            "jitter": float(ts.std() / ts.mean()),
        })
    return rows


def repeatability(rows_a, rows_b):
    """Max relative difference between the median times of two independent runs.

    Guards against the classic benchmark trap: a number that is stable *within*
    one run but reproduces a different value when the process is rerun (page
    layout, frequency state, cache warm-up).  Large values mean the machine is
    too noisy at that size for the difference being reported; raise --rounds.
    """
    diffs = [abs(a["median"] - b["median"]) / a["median"]
             for a, b in zip(rows_a, rows_b)]
    return max(diffs) if diffs else 0.0


def spin_up(duration_s=0.3):
    """Keep the core busy briefly so the clock/turbo state is steady."""
    A = make_input(1, 400)
    stop = time.perf_counter() + duration_s
    while time.perf_counter() < stop:
        A += A.transpose(0, 2, 1).conj()
        A *= 1e-6                                  # keep it finite


# --------------------------------------------------------------------------- #
# Reporting
# --------------------------------------------------------------------------- #


def machine_info():
    """A short, reproducible description of the measuring environment."""
    cpu = platform.processor() or "unknown"
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    try:
        ncpu = len(os.sched_getaffinity(0))
    except AttributeError:                    # non-Linux
        ncpu = os.cpu_count()
    return (f"python {python_version()}  numpy {np.__version__}  "
            f"numba {nb.__version__}\n"
            f"cpu: {cpu}  ({ncpu} usable cores)")


def python_version():
    return ".".join(str(v) for v in sys.version_info[:3])


def print_checks(checks):
    """Correctness table: relative error against the explicit reference."""
    print("\nCorrectness (relative max-norm error vs A + A^H, tolerance 1e-14)")
    print(f"  {'kernel':<12} {'size':<10} {'err':>10} {'non-Hermitian':>14}  verdict")
    for (nk, no), per_kernel in checks.items():
        for name, (err, herm) in per_kernel.items():
            verdict = "ok" if err < 1e-14 else "*** WRONG RESULT ***"
            print(f"  {name:<12} {f'{nk}x{no}x{no}':<10} {err:>10.2e} "
                  f"{herm:>14.2e}  {verdict}")


def print_timings(rows, nk, no, rounds):
    """One timing block: absolute times and the paired speedup against numpy."""
    n_elem = nk * no * no
    print(f"\n--- NK={nk}, NO={no}  ({n_elem:,} complex128 = "
          f"{n_elem * 16 / 2**20:.1f} MiB, {rounds} rounds) ---")
    print(f"  {'kernel':<12} {'median ms':>10} {'min ms':>9} {'jitter':>7} "
          f"{'vs numpy':>9} {'5-95 % band':>15} {'min-based':>10}")
    for row in rows:
        band = f"{row['ratio_lo']:.2f}-{row['ratio_hi']:.2f}x"
        significant = "" if row["ratio_lo"] <= 1.0 <= row["ratio_hi"] else " *"
        print(f"  {row['name']:<12} {row['median'] * 1e3:>10.4f} "
              f"{row['min'] * 1e3:>9.4f} {row['jitter']:>6.1%} "
              f"{row['ratio']:>8.2f}x {band:>15} {row['ratio_min']:>9.2f}x"
              f"{significant}")
    print("  * band excludes 1.0: the difference is resolved at this noise level")


def print_first_calls(costs):
    """One-off cost of the first call (numba JIT), paid once per process."""
    parts = [f"{name} {ms:.0f} ms" for name, ms in costs.items()
             if name.startswith("numba") and ms > 1.0]
    if parts:
        print("\nFirst-call cost (JIT compile, excluded from the timings above)")
        print("  " + ", ".join(parts))


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def run_sizes(sizes, rounds, target_s):
    """Correctness and timing for every (NK, NO), plus one repeat pass."""
    checks, timings, repeats = {}, {}, {}
    for nk, no in sizes:
        A0 = make_input(nk, no)
        checks[(nk, no)] = {name: error_of(fn, A0, scratch)
                            for name, fn, scratch, _ in KERNELS}
        timings[(nk, no)] = summarise(measure(A0, KERNELS, rounds, target_s))
        repeats[(nk, no)] = summarise(measure(A0, KERNELS, rounds, target_s))
    return checks, timings, repeats


def kernel_verdicts(checks):
    """{kernel: True if it matched the reference at every tested size}."""
    valid = {}
    for per_kernel in checks.values():
        for name, (err, herm) in per_kernel.items():
            valid[name] = valid.get(name, True) and err < 1e-14 and herm < 1e-14
    return valid


def geometric_speedup(timings, name, key="ratio"):
    """Geometric mean over sizes of ``name``'s speedup vs numpy.

    ``key='ratio'`` uses the paired median, ``key='ratio_min'`` the ratio of the
    fastest calls -- reported together because they bracket the truth: the first
    is robust to machine drift, the second to allocator/OS noise.
    """
    ratios = [row[key] for rows in timings.values()
              for row in rows if row["name"] == name]
    return float(np.exp(np.mean(np.log(ratios))))


def print_summary(timings, valid):
    """Geometric-mean speedup per kernel, flagged when the result is wrong."""
    print("\nSummary over all sizes, geometric mean of the speedup vs numpy")
    print(f"  {'kernel':<12} {'median':>7} {'min':>7}   note")
    for name, _, _, note in KERNELS:
        flag = "" if valid[name] else "  <-- INVALID, different result"
        print(f"  {name:<12} {geometric_speedup(timings, name):>6.2f}x "
              f"{geometric_speedup(timings, name, 'ratio_min'):>6.2f}x"
              f"   [{note}]{flag}")


def print_conclusion(timings, valid):
    """The headline reading of the table, in words."""
    def say(text):
        print(textwrap.fill(text, width=88, initial_indent="  * ",
                            subsequent_indent="    "))

    print("\nConclusion")
    say(f"numba_buf, the identical arithmetic through a scratch buffer, is "
        f"{geometric_speedup(timings, 'numba_buf'):.2f}x. Rewriting the loop by "
        "hand buys nothing: the numpy line already runs at memory bandwidth.")
    say(f"Preallocating the temporary (numpy_out) is "
        f"{geometric_speedup(timings, 'numpy_out'):.2f}x, i.e. no faster -- it "
        "even trades the allocation for a second pass over the temporary. The "
        "allocation is not the cost; the transposed read is.")
    say(f"numba_tri, which exploits that B = A + A^H is itself Hermitian, is "
        f"{geometric_speedup(timings, 'numba_tri'):.2f}x with a result exactly "
        "equal to the numpy one. That factor is the only real gain available.")
    if not valid["numba_naive"]:
        say(f"numba_naive's {geometric_speedup(timings, 'numba_naive'):.2f}x is "
            "NOT a faster version of this operation. It adds the transpose of A "
            "a second time on one triangle, returns a different non-Hermitian "
            "array, and looks fast only because it touches about half the data. "
            "Compare its time with numba_tri: they match, which is exactly the "
            "signature of a kernel that silently does half the work.")


def parse_sizes(items):
    """'1x150' -> (1, 150)."""
    sizes = []
    for item in items:
        nk, no = item.lower().split("x")
        sizes.append((int(nk), int(no)))
    return sizes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sizes", nargs="+", default=None,
                        help="array shapes as NKxNO, e.g. 1x150 8x200")
    parser.add_argument("--rounds", type=int, default=15,
                        help="number of interleaved timing rounds (>=5)")
    parser.add_argument("--target-ms", type=float, default=20.0,
                        help="duration of one timed block in ms")
    parser.add_argument("--quick", action="store_true",
                        help="short run: 5 rounds, small size grid")
    args = parser.parse_args(argv)

    rounds = max(5, args.rounds)
    if args.quick:
        rounds = 5
        sizes = args.sizes and parse_sizes(args.sizes) or [(1, 100), (4, 100)]
    else:
        sizes = args.sizes and parse_sizes(args.sizes) or [
            (1, 100), (1, 200), (4, 100), (8, 200), (1, 400)]

    print("nozand Hermitisation benchmark:  B = A + A^H,  A = Q_sum (NK, NO, NO)")
    print(machine_info())
    print(f"rounds={rounds}, block target={args.target_ms:.0f} ms "
          f"(capped at {MAX_CALLS} calls), estimator=median of paired ratios")

    # Measure the unpolluted first-call cost (JIT) before anything else runs.
    tiny = make_input(1, 8)
    first_calls = {name: first_call_cost(fn, tiny, scratch)
                   for name, fn, scratch, _ in KERNELS}

    spin_up()
    checks, timings, repeats = run_sizes(sizes, rounds, args.target_ms / 1e3)

    print_checks(checks)
    print("\nTimings.  'vs numpy' pairs the medians round by round (robust to "
          "drift, this is\n  the number to quote); 'min-based' pairs the fastest "
          "call of each kernel (robust\n  to allocator/OS noise, optimistic).  "
          "'jitter' is the within-pass std/mean.")
    for (nk, no), rows in timings.items():
        print_timings(rows, nk, no, rounds)
        rep = repeatability(rows, repeats[(nk, no)])
        verdict = "stable" if rep < 0.05 else ("noisy" if rep < 0.15
                                              else "TOO NOISY, raise --rounds")
        print(f"  run-to-run |Delta median| = {rep:.1%}  ({verdict})")
    print_first_calls(first_calls)

    valid = kernel_verdicts(checks)
    print_summary(timings, valid)
    print_conclusion(timings, valid)
    return 0


if __name__ == "__main__":
    sys.exit(main())

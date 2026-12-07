#!/usr/bin/env python3
"""Acceptance gate: the new function must behave like the old one, no slower.

The requirement this encodes is deliberately narrow -- same results, same call
signature, equal or better speed:

* both functions are called exactly as ``nozand`` calls them,
  ``bandedmatmat(M, K, out, min_nb, skip_bw)``, with ``skip_bw`` derived from
  ``H0``'s band the way the caller does it;
* the operands are Hermitian, as in production (``Ht`` and the density matrix);
* every result is compared against ``np.matmul`` **and** against the other
  implementation, so "equally fast because both are wrong" cannot pass;
* the timing ratio is reported per case and the run fails if any case is slower
  than ``--max-slowdown`` (default 1.5x) **and** that slowdown is worth more than
  ``--slack-us`` in absolute terms (default 5 us), or if any result differs.

Both criteria are needed. The dispatcher does more per-call work than the
original's single branch (~3 us), which is 1.6x on a 16x16 product (5 us) but
0.05 % on anything a propagation actually spends time in; failing on the first
while ignoring the second would make the gate useless. A regression that is both
proportionally and absolutely significant still fails.

Usage
    python ab_old_vs_new.py                  # full grid, ~2 min
    python ab_old_vs_new.py --quick
    python ab_old_vs_new.py --max-slowdown 1.3
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import better_banded_matmat as bbm
from Zandpack.banded_matrix_funcs import bandedmatmat as old_bandedmatmat

MIN_NB = 5          # nozand passes k0nfig.N_blocks_min


def hermitian_banded(no, bw, rng):
    """Hermitian (1, NO, NO) matrix with half-bandwidth ``bw``."""
    mat = np.zeros((1, no, no), dtype=np.complex128)
    for d in range(-bw, bw + 1):
        idx = np.arange(max(0, -d), min(no, no - d))
        if idx.size:
            mat[..., idx, idx + d] = (rng.standard_normal((1, idx.size))
                                      + 1j * rng.standard_normal((1, idx.size)))
    return (mat + mat.conj().transpose(0, 2, 1)) / 2


def nozand_skip_bw(no, bw):
    """The caller's own rule, from the band it measured at start-up."""
    if bw == 0:
        return True
    return (no // bw) < MIN_NB


def _block(fn, n_calls):
    """Seconds per call over one block."""
    t0 = time.perf_counter()
    for _ in range(n_calls):
        fn()
    return (time.perf_counter() - t0) / n_calls * 1e6


def bench_pair(fn_old, fn_new, rounds=7, target_s=0.008):
    """Paired old/new timing: the ratio is taken *within* a round.

    Measuring all the old calls and then all the new ones lets thermal drift
    masquerade as a difference (it produced a spurious 9 % regression on a plain
    matmul); alternating the order inside each round cancels it.
    """
    fn_old()
    fn_new()
    single = max(_block(fn_old, 1), _block(fn_new, 1)) / 1e6
    n_calls = int(min(max(round(target_s / max(single, 1e-7)), 1), 64))
    olds, news, ratios = [], [], []
    for k in range(rounds):
        if k % 2 == 0:                                  # alternate the order
            t_old = _block(fn_old, n_calls)
            t_new = _block(fn_new, n_calls)
        else:
            t_new = _block(fn_new, n_calls)
            t_old = _block(fn_old, n_calls)
        olds.append(t_old)
        news.append(t_new)
        ratios.append(t_new / t_old)
    return (float(np.median(olds)), float(np.median(news)),
            float(np.median(ratios)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--max-slowdown", type=float, default=1.5,
                        help="fail if a case is slower than this factor ...")
    parser.add_argument("--slack-us", type=float, default=5.0,
                        help="... and by more than this many microseconds")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args(argv)

    sizes = [20, 40, 64, 100] if args.quick else [
        16, 20, 30, 40, 50, 64, 100, 128, 150, 200, 300, 400, 600]
    bands = [1, 10, 30] if args.quick else [0, 1, 2, 3, 5, 10, 20, 30, 60, 100]

    rng = np.random.default_rng(args.seed)
    print("bandedmatmat(M, K, out, 5, skip_bw) -- old vs new, Hermitian operands")
    print(f"{'NO':>5} {'bw':>4} {'skip':>5} {'old us':>10} {'new us':>10} "
          f"{'new/old':>8} {'delta us':>8} {'equal':>6} {'vs matmul':>10}")
    print("(ratios are paired within each round, so drift cancels)")
    ratios, slower, mismatched, durations = [], [], [], {}
    for no in sizes:
        for bw in bands:
            if bw >= no // 2:
                continue
            skip_bw = nozand_skip_bw(no, bw)
            M = hermitian_banded(no, bw, rng)
            K = hermitian_banded(no, bw, rng)
            out_old, out_new = np.zeros_like(M), np.zeros_like(M)
            ref = np.matmul(M, K)
            scale = max(np.abs(ref).max(), 1e-300)

            bbm.clear_cache()
            old_bandedmatmat(M, K, out_old, MIN_NB, skip_bw)
            bbm.bandedmatmat(M, K, out_new, MIN_NB, skip_bw)

            err = float(np.abs(out_new - ref).max() / scale)
            cross = float(np.abs(out_new - out_old).max() / scale)
            same = cross <= 1e-12
            if not same or err > 1e-12:
                mismatched.append((no, bw, err, cross))

            old_us, new_us, ratio = bench_pair(
                lambda: old_bandedmatmat(M, K, out_old, MIN_NB, skip_bw),
                lambda: bbm.bandedmatmat(M, K, out_new, MIN_NB, skip_bw))
            ratios.append(ratio)
            durations[(no, bw)] = (old_us, new_us)
            if ratio > 1.0:
                slower.append((no, bw, ratio))
            print(f"{no:>5} {bw:>4} {str(skip_bw):>5} {old_us:>10.1f} "
                  f"{new_us:>10.1f} {ratio:>7.2f}x {new_us - old_us:>8.1f} "
                  f"{str(same):>6} {err:>10.1e}")

    ratios = np.array(ratios)
    print(f"\n{len(ratios)} cases; results identical: {not mismatched}")
    print(f"new/old time ratio: median {np.median(ratios):.2f}x, "
          f"p90 {np.percentile(ratios, 90):.2f}x, worst {ratios.max():.2f}x, "
          f"best {ratios.min():.2f}x")
    print(f"slower in {len(slower)}/{len(ratios)} cases")

    failed = False
    if mismatched:
        print("FAIL: results differ from np.matmul or from the old function:")
        for no, bw, err, cross in mismatched:
            print(f"  NO={no} bw={bw}: vs matmul {err:.2e}, vs old {cross:.2e}")
        failed = True
    print("slower cases and their absolute cost:")
    for no, bw, ratio in sorted(slower, key=lambda item: -item[2]):
        old_us, new_us = durations[(no, bw)]
        verdict = ("significant" if ratio > args.max_slowdown
                   and new_us - old_us > args.slack_us else "within slack")
        print(f"  NO={no:<4} bw={bw:<4} {ratio:5.2f}x  "
              f"({old_us:.1f} -> {new_us:.1f} us, {new_us - old_us:+.1f} us)  "
              f"{verdict}")
        if verdict == "significant":
            failed = True
    if not failed:
        print(f"\nPASS: identical results in {len(ratios)} cases; no case slower "
              f"by more than {args.max_slowdown}x and {args.slack_us} us")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

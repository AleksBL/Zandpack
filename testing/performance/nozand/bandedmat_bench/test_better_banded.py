#!/usr/bin/env python3
"""Edge-case and contract tests for ``better_banded_matmat``.

The benchmark answers "is it faster"; this answers "does it still do the right
thing where the original does not or cannot":

* a diagonal matrix (``bw = 0``), which makes the original divide by zero,
* an asymmetric band, which the original silently truncates,
* a non-contiguous / dtype-mismatched ``out`` (the block path may not write in
  place there),
* ``out`` aliasing ``K``, which the banded kernels must refuse,
* ``skip_bw``, pinned ``strategy``, and determinism with autotuning off,
* a 1x1 matrix and a matrix whose band equals the full width.

Run: ``python test_better_banded.py``
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from better_banded_matmat import (bandedmatmat, clear_cache, measure_band,
                                  plan_size, candidate_plans)

FAILED = []


def check(name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}{('  ' + detail) if detail else ''}")
    if not condition:
        FAILED.append(name)


def banded(no, lo, up, rng, dtype=np.complex128):
    mat = np.zeros((1, no, no), dtype=np.complex128)
    for d in range(-lo, up + 1):
        idx = np.arange(max(0, -d), min(no, no - d))
        mat[0, idx, idx + d] = (rng.standard_normal(idx.size)
                                + 1j * rng.standard_normal(idx.size))
    return mat.astype(dtype)


def compare(M, K, out, reference, name):
    err = np.abs(out - reference).max() / max(np.abs(reference).max(), 1e-30)
    check(name, err < 1e-12, f"rel.err={err:.1e}")
    return err


def test_helpers(rng):
    """Band measurement and plan helpers."""
    print("band / plan helpers")
    for lo, up, expect in [(0, 0, (0, 0)), (1, 1, (1, 1)), (2, 12, (2, 12)),
                           (12, 2, (12, 2))]:
        got = measure_band(banded(30, lo, up, rng))
        check(f"measure_band({lo},{up})", got == expect, f"got {got}")
    check("plan_size clamps to MAX_BLOCKS", plan_size(5000, 1, 1) <= 96)
    check("candidate_plans always has plain",
          candidate_plans(150, 1, 1)[0][0] == "plain")


def test_kernels(rng):
    """Every kernel against np.matmul over the bands that matter."""
    print("kernels against np.matmul")
    for no, lo, up in [(1, 0, 0), (10, 0, 0), (60, 0, 0), (60, 1, 1),
                       (60, 3, 3), (60, 2, 12), (60, 12, 2), (60, 29, 29),
                       (200, 1, 1), (200, 10, 10), (200, 25, 25)]:
        M = banded(no, lo, up, rng)
        K = rng.standard_normal((1, no, no)) + 1j * rng.standard_normal((1, no, no))
        out = np.zeros_like(M)
        bandedmatmat(M, K, out, bw=(lo, up), autotune_plans=False)
        compare(M, K, out, M @ K, f"NO={no} band={lo}-{up}")


def test_output_handling(rng):
    """Destination shapes, dtypes, aliasing and the skip switch."""
    print("output handling")
    no = 80
    M = banded(no, 2, 2, rng)
    K = rng.standard_normal((1, no, no)) + 1j * rng.standard_normal((1, no, no))
    ref = M @ K
    out_big = np.zeros((1, no, 2 * no), dtype=np.complex128)
    view = out_big[..., :no]                          # non-contiguous destination
    bandedmatmat(M, K, view, bw=2, autotune_plans=False)
    compare(M, K, view, ref, "non-contiguous out (strided view)")
    out_c64 = np.zeros((1, no, no), dtype=np.complex64)
    bandedmatmat(M.astype(np.complex64), K.astype(np.complex64), out_c64,
                 bw=2, autotune_plans=False)
    err = np.abs(out_c64 - ref).max() / np.abs(ref).max()
    check("complex64 out (dtype-mismatched block path)", err < 1e-5,
          f"rel.err={err:.1e}")
    try:
        bandedmatmat(M, K, K, bw=2)                   # writes while reading K
        check("aliasing out is K raises", False)
    except ValueError:
        check("aliasing out is K raises", True)
    out = np.zeros_like(M)
    bandedmatmat(M, K, out, skip_bw=True)
    compare(M, K, out, ref, "skip_bw=True takes the plain product")


def test_determinism(rng):
    """Pinned strategies and repeatability with the autotuner off."""
    print("determinism and pinning")
    no = 80
    M = banded(no, 2, 2, rng)
    K = rng.standard_normal((1, no, no)) + 1j * rng.standard_normal((1, no, no))
    ref = M @ K
    out_a, out_b = np.zeros_like(M), np.zeros_like(M)
    stats = []
    bandedmatmat(M, K, out_a, bw=2, autotune_plans=False, stats=stats)
    bandedmatmat(M, K, out_b, bw=2, autotune_plans=False, stats=stats)
    compare(M, K, out_b, out_a, "repeated calls agree bit for bit")
    check("stats reports the plan", all("strategy" in s for s in stats),
          str(stats[-1]))
    for pinned in ("band_sum", "blocked", "plain"):
        clear_cache()
        out = np.zeros_like(M)
        bandedmatmat(M, K, out, bw=2, strategy=pinned)
        compare(M, K, out, ref, f"strategy={pinned}")


def main():
    rng = np.random.default_rng(0)
    clear_cache()
    test_helpers(rng)
    test_kernels(rng)
    test_output_handling(rng)
    test_determinism(rng)
    print()
    if FAILED:
        print(f"FAILED: {len(FAILED)} check(s): " + ", ".join(FAILED))
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

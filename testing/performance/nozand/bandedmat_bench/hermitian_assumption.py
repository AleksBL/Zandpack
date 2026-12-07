#!/usr/bin/env python3
"""What does ``bandedmatmat`` actually require of ``M``?

The claim to test: "the current implementation is only correct for Hermitian
matrices, which explains the asymmetric-band failure".

The implementation takes ``_bl`` = the *lower* bandwidth from
``scipy.linalg.bandwidth`` and lets each row block see one block of columns on
either side (``comb_idx`` = previous + current + next block).  So the columns
that contribute to rows ``[r0, r1)`` must all lie inside that window:

    needed      [r0 - lower, r1 + upper)
    available   [r0 - w,      r1 + w)        with w = one block width

i.e. ``lower <= w`` (always true, since ``w = NO // (NO // lower) >= lower``) and
``upper <= w``.  Hermiticity makes ``upper == lower`` and therefore satisfies the
second condition, but it is *not* what is required: what is required is that the
band be symmetric in extent, and the values may be anything.

This script measures that:

1. values do not matter -- random non-Hermitian matrices with a symmetric band
   are reproduced exactly;
2. the failure appears exactly when ``upper > w``, not when ``M`` stops being
   Hermitian;
3. Hermitian matrices always measure ``lower == upper``, so they can never trip
   the condition -- which is why the routine is safe inside ``nozand`` today.

Run: ``python hermitian_assumption.py``
"""

from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
from scipy.linalg import bandwidth

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from Zandpack.banded_matrix_funcs import bandedmatmat as original


def banded(no, lo, up, rng, hermitian=False):
    """``(1, no, no)`` matrix with entries on diagonals ``-lo .. up``."""
    mat = np.zeros((1, no, no), dtype=np.complex128)
    for d in range(-lo, up + 1):
        idx = np.arange(max(0, -d), min(no, no - d))
        mat[0, idx, idx + d] = (rng.standard_normal(idx.size)
                                + 1j * rng.standard_normal(idx.size))
    if hermitian:                       # mirror the lower half from the upper one
        mat = (mat + mat.conj().transpose(0, 2, 1)) / 2
    return mat


def one_run(M, rng):
    """Relative error of the original against np.matmul, plus its block width."""
    no = M.shape[-1]
    K = rng.standard_normal((1, no, no)) + 1j * rng.standard_normal((1, no, no))
    out = np.zeros_like(M)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")                     # NO // 0 case
        original(M, K, out, 5, False)
    ref = M @ K
    err = np.abs(out - ref).max() / max(np.abs(ref).max(), 1e-30)
    lower, upper = bandwidth(M)
    lower, upper = int(np.max(lower)), int(np.max(upper))
    n_blocks = no // max(lower, 1)
    width = no / max(n_blocks, 1)
    return err, lower, upper, width


def patched(M, K, out, min_nb=5, skip_bw=False):
    """The original with only its band line fixed: max(lower, upper)."""
    if skip_bw:
        np.matmul(M, K, out=out)
        return out
    lower, upper = bandwidth(M)
    half = max(int(np.max(lower)), int(np.max(upper)))        # was: lower only
    no = M.shape[-1]
    n_blocks = no // half if half else 0
    if half == 0 or n_blocks < min_nb:                        # was: only n_blocks
        np.matmul(M, K, out=out)
        return out
    idx = np.array_split(np.arange(no), n_blocks)
    for block in range(n_blocks):
        rows = idx[block]
        cols = idx[block].copy()
        if block != 0:
            cols = np.hstack((idx[block - 1], cols))
        if block != n_blocks - 1:
            cols = np.hstack((cols, idx[block + 1]))
        out[..., rows, :] = np.matmul(M[..., rows[:, None], cols[None, :]],
                                      K[..., cols, :])
    return out


def main():
    rng = np.random.default_rng(0)
    no = 120

    print("1. values do not matter: symmetric band, non-Hermitian values")
    for lo, up in [(1, 1), (3, 3), (10, 10)]:
        M = banded(no, lo, up, rng)
        err, lower, upper, width = one_run(M, rng)
        asym = np.abs(M - M.conj().transpose(0, 2, 1)).max()
        print(f"   band {lo}-{up}: |M - M^H|max = {asym:6.2f} (not Hermitian), "
              f"rel.err = {err:.1e}  -> {'ok' if err < 1e-12 else 'WRONG'}")

    print("\n2. Hermitian values: the band is symmetric by construction")
    for lo, _ in [(1, 1), (3, 3), (10, 10)]:
        M = banded(no, lo, lo, rng, hermitian=True)
        err, lower, upper, width = one_run(M, rng)
        print(f"   band {lo}-{lo}: measured lower/upper = {lower}/{upper}, "
              f"rel.err = {err:.1e}  -> {'ok' if err < 1e-12 else 'WRONG'}")

    print("\n3. the fix is the band line, not the values: "
          "max(lower, upper) and a zero guard")
    for lo, up in [(2, 12), (12, 2), (10, 11), (0, 0), (3, 9)]:
        M = banded(no, lo, up, rng)
        K = rng.standard_normal((1, no, no)) + 1j * rng.standard_normal((1, no, no))
        out = np.zeros_like(M)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            patched(M, K, out)
        err = np.abs(out - M @ K).max() / np.abs(M @ K).max()
        print(f"   band {lo}-{up}: patched original rel.err = {err:.1e}"
              f"  -> {'ok' if err < 1e-12 else 'WRONG'}")

    print("\n4. asymmetric band: failure boundary is upper > block width, "
          f"NOT Hermiticity (NO={no})")
    print(f"   {'lower':>5} {'upper':>5} {'blocks':>6} {'width':>6} "
          f"{'rel.err':>10}  verdict")
    for lo in (2, 3, 5, 10):
        for up in sorted({lo, lo + 1, lo + 2, 2 * lo, 3 * lo, 4 * lo}):
            if up >= no:
                continue
            M = banded(no, lo, up, rng)
            err, lower, upper, width = one_run(M, rng)
            verdict = "ok" if err < 1e-12 else "WRONG"
            flag = "  <- upper > width" if upper > width else ""
            print(f"   {lo:>5} {up:>5} {no // max(lower, 1):>6} {width:>6.1f} "
                  f"{err:>10.1e}  {verdict}{flag}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

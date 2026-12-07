#!/usr/bin/env python3
"""Exhaustive correctness tests for ``better_banded_matmat.bandedmatmat``.

The reference is always ``np.matmul`` on the same operands, plus two independent
references for the small cases (a naive triple loop and the ``(K^T M^T)^T``
identity) so a systematic index error cannot hide behind a matching BLAS call.

Covered here
------------
1. ``systematic``   -- every (NO, band) pair of a grid, every kernel, forced and
   auto, including asymmetric bands (the case the original silently truncates).
2. ``blocks``       -- the block plan on its own: irregular and one-block cases,
   forced block counts, edge blocks where the column window clips at 0/NO.
3. ``patterns``     -- diagonal, identity, all-zero, triangular, permutation,
   dense, bands with holes, Hermitian and non-Hermitian values.
4. ``batches``      -- NK = 1, 3, a different band per k, and a 4D batch.
5. ``dtypes``       -- complex128/complex64/float64/float32 and magnitudes from
   1e-150 to 1e150, each compared in its own precision.
6. ``out_layouts``  -- C/F order, offset and strided destinations, casting to a
   narrower ``out`` dtype.
7. ``guards``       -- the contract: shape and batch mismatches, ``out`` aliasing
   ``M`` or ``K``, a band promise that is too small (must raise, not truncate),
   ``verify_band=False``, ``skip_bw``, pinned strategies, ``stats``,
   determinism, cache clearing, autotune on/off agreement.
8. ``band``         -- ``measure_band`` against ``scipy.linalg.bandwidth`` for
   random patterns, holes, empty rows and corner entries.
9. ``independent``  -- a naive Python triple loop, the ``(K^T M^T)^T`` identity
   and ``scipy.sparse.csr_matrix @ K`` as references that do not share code with
   the kernels.
10. ``fuzz``        -- randomized (NO, band, strategy, dtype, holes, batch)
   cases, 1500 by default (``--fuzz N``).
11. ``large``       -- NO = 512 and 1000, where ``MAX_BLOCKS`` clamps the plan.
12. ``degenerate``  -- empty batches, 0x0 matrices, read-only and big-endian
   destinations, mixed dtypes.
13. ``call patterns`` -- the exact call shapes ``nozand`` uses at both of its
   sites, including the worker's double-transposed operands.
14. ``hermitian``    -- the production case: Hermitian ``H`` times Hermitian
   ``sigma`` over every band, plus zero-diagonal, purely imaginary, holey,
   complex64, batched and zero-matrix variants.
15. ``caching``      -- a cached plan must not override ``min_nb`` or
   ``autotune_plans``, the model plan must be reproducible, and only one scratch
   buffer may be held.

Usage
    python test_exhaustive.py            # full run, ~1-2 min
    python test_exhaustive.py --quick     # small grid, ~10 s
    python test_exhaustive.py -v          # list every case
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
from scipy.linalg import bandwidth

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import better_banded_matmat as bbm

TOLERANCE = {"complex128": 1e-12, "float64": 1e-12,
             "complex64": 1e-5, "float32": 1e-5}


class Suite:
    """Tiny assertion collector: never stops at the first failure."""

    def __init__(self, verbose=False, quiet=False):
        self.verbose = verbose
        self.quiet = quiet
        self.checks = 0
        self.failures = []

    def check(self, name, ok, detail=""):
        self.checks += 1
        if not ok:
            self.failures.append(f"{name}  {detail}")
            if not self.quiet:
                print(f"  FAIL  {name}  {detail}")
        elif self.verbose and not self.quiet:
            print(f"  ok    {name}  {detail}")

    def compare(self, name, out, ref, dtype):
        """Relative max-norm agreement with ``ref`` at the dtype's tolerance."""
        if ref.size == 0:                       # empty batch or 0x0 matrix
            self.check(name, out.shape == ref.shape and out.size == 0,
                       f"empty result, shape {out.shape}")
            return 0.0
        scale = float(np.abs(ref).max())
        if scale == 0.0:
            err = 0.0 if np.all(out == 0) else np.inf
        else:
            err = float(np.abs(out - ref).max() / scale)
        tol = TOLERANCE.get(np.dtype(dtype).name, 1e-12)
        self.check(name, err <= tol, f"rel.err={err:.2e} (tol {tol:.0e})")
        return err


# --------------------------------------------------------------------------- #
# Test systems
# --------------------------------------------------------------------------- #


def banded(no, lo, up, rng, dtype=np.complex128, nk=1):
    """Random values on the diagonals ``-lo .. up`` (Hermiticity not implied)."""
    mat = np.zeros((nk, no, no), dtype=np.complex128)
    for d in range(-lo, up + 1):
        idx = np.arange(max(0, -d), min(no, no - d))
        if idx.size == 0:
            continue
        mat[..., idx, idx + d] = (rng.standard_normal((nk, idx.size))
                                  + 1j * rng.standard_normal((nk, idx.size)))
    if np.dtype(dtype).kind == "f":
        mat = mat.real
    return mat.astype(dtype)


def dense(shape, rng, dtype=np.complex128):
    """Dense random operand in the requested dtype."""
    if np.dtype(dtype).kind == "f":
        return rng.standard_normal(shape).astype(dtype)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(dtype)


def product(M, K, out, suite, name, dtype, **kwargs):
    """Call the implementation and compare with ``np.matmul``."""
    bbm.bandedmatmat(M, K, out, **kwargs)
    suite.compare(name, out, np.matmul(M, K), dtype)


def reference_naive(M, K):
    """Pure-Python triple loop: the most independent reference there is."""
    ref = np.zeros((M.shape[0], M.shape[-1], K.shape[-1]), dtype=np.complex128)
    for k in range(M.shape[0]):
        for i in range(M.shape[-1]):
            acc = 0.0 + 0.0j
            for j in range(M.shape[-1]):
                if M[k, i, j] != 0:
                    acc += M[k, i, j] * K[k, j, :]
            ref[k, i, :] = acc
    return ref


# --------------------------------------------------------------------------- #
# 1. systematic grid
# --------------------------------------------------------------------------- #


def test_systematic(suite, rng, quick=False):
    print("\n1. systematic (NO x band x kernel) against np.matmul")
    sizes = ([1, 2, 3, 5, 8, 13, 17, 31, 64, 97, 150] if quick
             else [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 24, 31,
                   32, 33, 40, 63, 64, 97, 101, 127, 128, 150, 199, 257])
    bands = ([(0, 0), (1, 1), (3, 3), (2, 7), (10, 10)] if quick
             else [(0, 0), (1, 1), (2, 2), (3, 3), (5, 5), (8, 8),
                   (1, 3), (3, 1), (2, 7), (7, 2), (10, 10), (20, 20)])
    for no in sizes:
        for lo, up in bands:
            if lo >= no and up >= no:
                continue                       # band wider than the matrix
            M = banded(no, lo, up, rng)
            K = dense((1, no, no), rng)
            out = np.zeros_like(M)
            for strategy in ("auto", "band_sum", "blocked"):
                bbm.bandedmatmat(M, K, out, bw=(lo, up), strategy=strategy)
                suite.compare(f"NO={no} band={lo}-{up} {strategy}",
                              out, np.matmul(M, K), np.complex128)


# --------------------------------------------------------------------------- #
# 2. block plan in isolation
# --------------------------------------------------------------------------- #


def test_blocks(suite, rng, quick=False):
    print("\n2. block plan: irregular edges, forced block counts")
    sizes = [5, 8, 13, 17, 33, 64, 97] if quick else [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 16, 17, 19, 24, 31, 33, 40,
        48, 64, 65, 97, 101, 127, 128, 199, 200, 257, 300]
    for no in sizes:
        for lo, up in ((1, 1), (2, 2), (5, 7), (7, 5)):
            if lo >= no and up >= no:
                continue
            M = banded(no, lo, up, rng)
            K = dense((1, no, no), rng)
            out = np.zeros_like(M)
            counts = {1, 2, 3, 5, 8, 13, max(1, no // 8), max(1, no // 3), no}
            for n_blocks in sorted(c for c in counts if c <= no):
                bbm.banded_blocked(M, K, out, lo, up, n_blocks)
                suite.compare(f"blocked NO={no} band={lo}-{up} blocks={n_blocks}",
                              out, np.matmul(M, K), np.complex128)


# --------------------------------------------------------------------------- #
# 3. structured patterns
# --------------------------------------------------------------------------- #


def hermitian(no, rng):
    """A genuinely Hermitian tridiagonal matrix (band symmetric, values too)."""
    mat = banded(no, 1, 1, rng)
    return (mat + mat.conj().transpose(0, 2, 1)) / 2


def corner_entry(no):
    """One nonzero at (0, NO-1): band (0, NO-1), i.e. the whole upper half."""
    mat = np.zeros((1, no, no), dtype=np.complex128)
    mat[0, 0, no - 1] = 1.0
    return mat


def test_patterns(suite, rng):
    print("\n3. structured patterns")
    no = 40
    eye = np.zeros((1, no, no), dtype=np.complex128)
    eye[0, np.arange(no), np.arange(no)] = 1.0
    K = dense((1, no, no), rng)
    cases = {"zero matrix": np.zeros((1, no, no), dtype=np.complex128),
             "identity": eye,
             "diagonal random": banded(no, 0, 0, rng),
             "permutation (band NO-1)": np.eye(no, dtype=np.complex128)[::-1][None],
             "dense random": dense((1, no, no), rng),
             "upper triangular": banded(no, 0, no - 1, rng),
             "lower triangular": banded(no, no - 1, 0, rng),
             "hermitian tridiagonal": hermitian(no, rng),
             "single corner entry": corner_entry(no)}
    holey = banded(no, 0, 0, rng)
    holey[0, np.arange(no - 9), np.arange(9, no)] = 2.0        # +9 with holes
    holey[0, np.arange(5, no), np.arange(no - 5)] = -3.0       # -5
    cases["holes (0,+9,-5)"] = holey
    for name, M in cases.items():
        real_lo, real_up = bbm.measure_band(M)
        for strategy in ("auto", "band_sum", "blocked", "plain"):
            out = np.zeros_like(M)
            bbm.bandedmatmat(M, K, out, strategy=strategy)
            suite.compare(f"{name} [{strategy}] band={real_lo}/{real_up}",
                          out, np.matmul(M, K), np.complex128)


# --------------------------------------------------------------------------- #
# 4. batches
# --------------------------------------------------------------------------- #


def test_batches(suite, rng):
    print("\n4. batched leading axes")
    no = 30
    for nk in (1, 3, 8):
        M = banded(no, 2, 2, rng, nk=nk)
        K = dense((nk, no, no), rng)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=2)
        suite.compare(f"NK={nk} band 2-2", out, np.matmul(M, K), np.complex128)

    # a different band per k: measure_band must take the union
    M = banded(no, 1, 1, rng, nk=3)
    M[1] = banded(no, 5, 5, rng)[0]
    M[2] = banded(no, 3, 8, rng)[0]
    suite.check("measure_band takes the union over k", bbm.measure_band(M) == (5, 8),
                str(bbm.measure_band(M)))
    K = dense((3, no, no), rng)
    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out)
    suite.compare("k-dependent bands, auto", out, np.matmul(M, K), np.complex128)

    M4 = np.tile(banded(20, 1, 1, rng), (2, 3, 1, 1))
    K4 = dense(M4.shape, rng)
    out4 = np.zeros_like(M4)
    bbm.bandedmatmat(M4, K4, out4, bw=1)
    suite.compare("4D batch (2,3,20,20)", out4, np.matmul(M4, K4), np.complex128)


# --------------------------------------------------------------------------- #
# 5. dtypes and magnitudes
# --------------------------------------------------------------------------- #


def test_dtypes(suite, rng):
    print("\n5. dtypes and magnitudes")
    no = 64
    for dtype in (np.complex128, np.complex64, np.float64, np.float32):
        M = banded(no, 2, 3, rng, dtype=dtype)
        K = dense((1, no, no), rng, dtype=dtype)
        out = np.zeros_like(M)
        for strategy in ("auto", "band_sum", "blocked"):
            bbm.bandedmatmat(M, K, out, bw=(2, 3), strategy=strategy)
            suite.compare(f"{np.dtype(dtype).name} [{strategy}]",
                          out, np.matmul(M, K), dtype)

    for scale in (1e-150, 1e-15, 1.0, 1e15, 1e150):
        M = banded(no, 2, 2, rng) * scale
        K = dense((1, no, no), rng) * scale
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=2)
        suite.compare(f"magnitude {scale:g}", out, np.matmul(M, K), np.complex128)

    # mixed magnitudes: a few huge entries next to tiny ones
    M = banded(no, 1, 1, rng)
    M[0] *= 10.0 ** rng.integers(-8, 8, size=(no, no))
    M[0, np.abs(M[0]) < 1e-30] = 0.0
    K = dense((1, no, no), rng)
    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, bw=1)
    suite.compare("mixed magnitudes", out, np.matmul(M, K), np.complex128)


# --------------------------------------------------------------------------- #
# 6. destination layouts
# --------------------------------------------------------------------------- #


def test_out_layouts(suite, rng):
    print("\n6. destination layouts")
    no = 60
    M = banded(no, 2, 2, rng)
    K = dense((1, no, no), rng)
    ref = np.matmul(M, K)
    for strategy in ("auto", "band_sum", "blocked", "plain"):
        out_f = np.zeros((1, no, no), dtype=np.complex128, order="F")
        bbm.bandedmatmat(M, K, out_f, bw=2, strategy=strategy)
        suite.compare(f"F-order out [{strategy}]", out_f, ref, np.complex128)

        holder = np.zeros((1, no, 2 * no), dtype=np.complex128)
        view = holder[..., no // 2: no // 2 + no]           # strided columns
        bbm.bandedmatmat(M, K, view, bw=2, strategy=strategy)
        suite.compare(f"strided column view [{strategy}]", view, ref, np.complex128)

        rows = np.zeros((1, 2 * no, no), dtype=np.complex128)
        row_view = rows[..., no // 2: no // 2 + no, :]      # offset rows
        bbm.bandedmatmat(M, K, row_view, bw=2, strategy=strategy)
        suite.compare(f"offset row view [{strategy}]", row_view, ref, np.complex128)

    out64 = np.zeros((1, no, no), dtype=np.complex64)
    for strategy in ("auto", "band_sum", "blocked"):
        bbm.bandedmatmat(M, K, out64, bw=2, strategy=strategy)
        suite.compare(f"complex64 out from complex128 operands [{strategy}]",
                      out64, ref.astype(np.complex64), np.complex64)

    # non-contiguous operands: an offset view of a bigger array, and F-order
    for strategy in ("auto", "band_sum", "blocked"):
        big = np.zeros((1, no + 1, no + 1), dtype=np.complex128)
        big[..., :no, :no] = M
        M_view = big[..., :no, :no]
        suite.check(f"M view is not C-contiguous [{strategy}]",
                    not M_view.flags["C_CONTIGUOUS"])
        out = np.zeros_like(M)
        bbm.bandedmatmat(M_view, K, out, bw=2, strategy=strategy)
        suite.compare(f"non-contiguous M [{strategy}]", out, ref, np.complex128)

        out = np.zeros_like(M)
        bbm.bandedmatmat(M, np.asfortranarray(K), out, bw=2, strategy=strategy)
        suite.compare(f"F-order K [{strategy}]", out, ref, np.complex128)


# --------------------------------------------------------------------------- #
# 7. contract and guards
# --------------------------------------------------------------------------- #


def expect_raises(suite, name, fn, kind=ValueError):
    try:
        fn()
    except kind:
        suite.check(name, True)
    except Exception as exc:                                # wrong exception
        suite.check(name, False, f"raised {type(exc).__name__}: {exc}")
    else:
        suite.check(name, False, "did not raise")


def _guard_fixture(rng):
    """A matrix whose real band is (2, 11), the reference and a scratch out."""
    no = 96
    M = banded(no, 2, 2, rng)
    M[0, np.arange(no - 11), np.arange(11, no)] = 1.5      # real band 2/11
    K = dense((1, no, no), rng)
    return M, K, np.matmul(M, K)


def test_guards_raises(suite, rng):
    """Everything the contract says must raise."""
    print("\n7a. contract: what must raise")
    M, K, _ref = _guard_fixture(rng)
    no = M.shape[-1]

    expect_raises(suite, "out shape mismatch",
                  lambda: bbm.bandedmatmat(M, K, np.zeros((1, no, no + 1), complex)))
    expect_raises(suite, "K shape mismatch",
                  lambda: bbm.bandedmatmat(M, np.zeros((1, no, no + 1), complex),
                                           np.zeros_like(M)))
    expect_raises(suite, "batch shape mismatch",
                  lambda: bbm.bandedmatmat(np.zeros((2, 20, 20), complex),
                                           np.zeros((3, 20, 20), complex),
                                           np.zeros((2, 20, 20), complex), bw=1))

    # write into the operand itself: the same object must be passed twice
    for strategy in ("auto", "band_sum", "blocked", "plain"):
        def into_M(s=strategy):
            alias = M.copy()
            bbm.bandedmatmat(alias, K, alias, bw=(2, 11), strategy=s)
        expect_raises(suite, f"out aliases M [{strategy}]", into_M)

        def into_K(s=strategy):
            alias = K.copy()
            bbm.bandedmatmat(M, alias, alias, bw=(2, 11), strategy=s)
        expect_raises(suite, f"out aliases K [{strategy}]", into_K)

    # the band promise: too small must raise, not truncate
    bbm.clear_cache()
    expect_raises(suite, "bw smaller than the real band",
                  lambda: bbm.bandedmatmat(M, K, np.zeros_like(M), bw=2))
    expect_raises(suite, "bw smaller (repeat, still raises)",
                  lambda: bbm.bandedmatmat(M, K, np.zeros_like(M), bw=2))
    # swapping lower/upper is the classic caller mistake and must not slip past
    for bw in ((11, 2), (2, 10), (1, 11)):
        bbm.clear_cache()
        expect_raises(suite, f"bw={bw!r} does not cover the band",
                      lambda v=bw: bbm.bandedmatmat(M, K, np.zeros_like(M), bw=v))

    # the band check is cached per (shape, dtype, band): after clear_cache() a
    # *denser* matrix with the same shape and the same bw promise must be caught
    bbm.clear_cache()
    denser = banded(no, 2, 20, rng)
    expect_raises(suite, "denser matrix, same bw promise -> raises after clear",
                  lambda: bbm.bandedmatmat(denser, K, np.zeros_like(M), bw=11))


def test_guards_behaviour(suite, rng):
    """What must work: accepted bands, switches, determinism, degenerate sizes."""
    print("\n7b. contract: what must work")
    M, K, ref = _guard_fixture(rng)
    out = np.zeros_like(M)

    for bw in ((2, 11), (11, 11), 30, (2, 40)):
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=bw)
        suite.compare(f"bw={bw!r} covers the band, accepted", out, ref,
                      np.complex128)
    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, bw=np.int64(11))
    suite.compare("bw given as np.int64", out, ref, np.complex128)

    bbm.clear_cache()
    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, bw=2, verify_band=False)   # documented opt-out
    err = float(np.abs(out - ref).max() / np.abs(ref).max())
    suite.check("verify_band=False skips the scan (may truncate)", err > 1e-3,
                f"rel.err={err:.2e}")

    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, skip_bw=True)
    suite.compare("skip_bw=True", out, ref, np.complex128)
    for strategy in ("band_sum", "blocked", "plain"):
        bbm.clear_cache()
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(2, 11), strategy=strategy)
        suite.compare(f"pinned {strategy}", out, ref, np.complex128)

    stats = []
    out_a, out_b = np.zeros_like(M), np.zeros_like(M)
    bbm.bandedmatmat(M, K, out_a, bw=(2, 11), autotune_plans=False, stats=stats)
    bbm.bandedmatmat(M, K, out_b, bw=(2, 11), autotune_plans=False, stats=stats)
    suite.check("stats reports strategy and width",
                all({"strategy", "width"} <= set(s) for s in stats), str(stats[-1]))
    suite.check("repeated calls agree bit for bit", np.array_equal(out_a, out_b))

    bbm.clear_cache()
    out_tuned = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out_tuned, bw=(2, 11))
    bbm.clear_cache()
    out_model = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out_model, bw=(2, 11), autotune_plans=False)
    suite.check("autotuned and model plans agree",
                np.allclose(out_tuned, out_model, atol=1e-12))

    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, bw=(2, 11), min_nb=10 ** 6)
    suite.compare("min_nb huge (forces plain)", out, ref, np.complex128)
    stats = []
    bbm.clear_cache()
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), min_nb=10 ** 6,
                     stats=stats)
    suite.check("min_nb huge really picks plain (the original's rule)",
                stats[-1]["strategy"] == "plain", str(stats[-1]))
    stats = []
    bbm.clear_cache()
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), min_nb=1, stats=stats)
    suite.check("min_nb=1 lets the model block again",
                stats[-1]["strategy"] != "plain", str(stats[-1]))

    for n in (1, 2):
        m = banded(n, 0, 0, rng)
        k = dense((1, n, n), rng)
        o = np.zeros_like(m)
        bbm.bandedmatmat(m, k, o)
        suite.compare(f"NO={n} degenerate", o, np.matmul(m, k), np.complex128)


# --------------------------------------------------------------------------- #
# 8. band detection
# --------------------------------------------------------------------------- #


def test_measure_band(suite, rng):
    print("\n8. measure_band against scipy.linalg.bandwidth")
    for trial in range(60):
        no = int(rng.integers(1, 40))
        M = np.zeros((1, no, no), dtype=np.complex128)
        nnz = int(rng.integers(0, max(2, no * no // 2)))
        if nnz:
            rows = rng.integers(0, no, size=nnz)
            cols = rng.integers(0, no, size=nnz)
            M[0, rows, cols] = rng.standard_normal(nnz) + 1j * rng.standard_normal(nnz)
        lower, upper = bandwidth(M)
        expected = (int(np.max(lower)), int(np.max(upper)))
        got = bbm.measure_band(M)
        suite.check(f"random pattern #{trial} NO={no}", got == expected,
                    f"got {got}, scipy {expected}")

    # the numpy fallback (scipy absent / float16) must agree with scipy's scan
    saved, bbm._scipy_bandwidth = bbm._scipy_bandwidth, None
    try:
        for trial in range(25):
            no = int(rng.integers(1, 40))
            M = np.zeros((1, no, no), dtype=np.complex128)
            nnz = int(rng.integers(0, max(2, no * no // 2)))
            if nnz:
                rows = rng.integers(0, no, size=nnz)
                cols = rng.integers(0, no, size=nnz)
                M[0, rows, cols] = (rng.standard_normal(nnz)
                                    + 1j * rng.standard_normal(nnz))
            lower, upper = bandwidth(M)
            expected = (int(np.max(lower)), int(np.max(upper)))
            suite.check(f"numpy fallback #{trial} NO={no}",
                        bbm.measure_band(M) == expected,
                        f"got {bbm.measure_band(M)}, scipy {expected}")
    finally:
        bbm._scipy_bandwidth = saved

    edge = np.zeros((1, 6, 6), dtype=np.complex128)
    suite.check("all-zero matrix -> (0, 0)", bbm.measure_band(edge) == (0, 0),
                str(bbm.measure_band(edge)))
    edge[0, 0, 5] = 1.0
    suite.check("single corner entry -> (0, 5)", bbm.measure_band(edge) == (0, 5),
                str(bbm.measure_band(edge)))
    edge[:] = 0.0
    edge[0, 5, 0] = 1.0
    suite.check("opposite corner -> (5, 0)", bbm.measure_band(edge) == (5, 0),
                str(bbm.measure_band(edge)))


# --------------------------------------------------------------------------- #
# 9. independent references
# --------------------------------------------------------------------------- #


def test_independent_refs(suite, rng):
    print("\n9. independent references (naive loop, transpose identity)")
    for no, lo, up in [(1, 0, 0), (2, 1, 1), (3, 0, 2), (4, 2, 1), (5, 1, 1),
                       (6, 3, 3), (6, 0, 5)]:
        M = banded(no, lo, up, rng, dtype=np.complex128)
        K = dense((1, no, no), rng)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(lo, up))
        suite.compare(f"naive loop NO={no} band={lo}-{up}", out,
                      reference_naive(M, K), np.complex128)

    for no, lo, up in [(30, 2, 2), (64, 5, 8), (97, 1, 1)]:
        M = banded(no, lo, up, rng)
        K = dense((1, no, no), rng)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(lo, up))
        transposed = np.matmul(K.transpose(0, 2, 1), M.transpose(0, 2, 1))
        suite.compare(f"(K^T M^T)^T identity NO={no} band={lo}-{up}",
                      out, transposed.transpose(0, 2, 1), np.complex128)

    # a completely different code path: scipy's sparse matrix product
    from scipy.sparse import csr_matrix
    for no, lo, up in [(40, 1, 1), (60, 3, 7), (80, 0, 0), (50, 9, 2)]:
        M = banded(no, lo, up, rng)
        K = dense((1, no, no), rng)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(lo, up))
        sparse_ref = np.stack([csr_matrix(M[0]) @ K[0]])
        suite.compare(f"scipy.sparse reference NO={no} band={lo}-{up}",
                      out, sparse_ref, np.complex128)


# --------------------------------------------------------------------------- #
# 10. randomized fuzzing
# --------------------------------------------------------------------------- #


def test_fuzz(suite, rng, n_cases=1500, max_no=80):
    """Random (NO, band, strategy, dtype, holes, batch) against ``np.matmul``.

    The grid of section 1 can only miss what nobody thought of; this samples the
    space instead -- asymmetric bands with a random margin, NO values that make
    the block plan irregular, diagonals zeroed at random so the pattern does not
    fill its band, and every kernel in the rotation.
    """
    print(f"\n10. randomized fuzzing ({n_cases} cases)")
    dtypes = [np.complex128, np.complex64, np.float64]
    strategies = ["auto", "band_sum", "blocked", "plain"]
    for case in range(n_cases):
        no = int(rng.integers(1, max_no + 1))
        lo = int(rng.integers(0, no))
        up = int(rng.integers(0, no))
        dtype = dtypes[int(rng.integers(0, len(dtypes)))]
        nk = int(rng.choice([1, 1, 1, 2, 4]))
        strategy = strategies[int(rng.integers(0, len(strategies)))]
        M = banded(no, lo, up, rng, dtype=dtype, nk=nk)
        if rng.random() < 0.4:                      # punch holes in the band
            rows = rng.integers(0, no, size=max(1, no // 3))
            cols = rng.integers(0, no, size=max(1, no // 3))
            M[..., rows, cols] = 0.0
        K = dense(M.shape, rng, dtype=dtype)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(lo, up), strategy=strategy,
                         verify_band=False)
        suite.compare(f"fuzz #{case} NO={no} band={lo}-{up} NK={nk} "
                      f"{np.dtype(dtype).name} [{strategy}]",
                      out, np.matmul(M, K), dtype)


# --------------------------------------------------------------------------- #
# 11. large NO (block-count clamping)
# --------------------------------------------------------------------------- #


def test_large(suite, rng):
    """A few big cases: ``MAX_BLOCKS`` clamps the plan and it must stay exact."""
    print("\n11. large NO")
    for no, lo, up, strategy in [(1000, 1, 1, "auto"), (1000, 3, 3, "blocked"),
                                 (512, 0, 0, "auto"), (512, 40, 40, "auto")]:
        M = banded(no, lo, up, rng)
        K = dense((1, no, no), rng)
        out = np.zeros_like(M)
        bbm.bandedmatmat(M, K, out, bw=(lo, up), strategy=strategy)
        suite.compare(f"NO={no} band={lo}-{up} [{strategy}]", out,
                      np.matmul(M, K), np.complex128)
    suite.check("plan is clamped by MAX_BLOCKS",
                bbm.plan_size(5000, 1, 1) <= bbm.MAX_BLOCKS,
                f"plan_size(5000,1,1)={bbm.plan_size(5000, 1, 1)}")


# --------------------------------------------------------------------------- #
# 12. degenerate shapes and exotic arrays
# --------------------------------------------------------------------------- #


def test_degenerate(suite, rng):
    """Empty batches, 0x0 matrices, read-only destinations, byte order."""
    print("\n12. degenerate shapes and exotic arrays")

    empty = np.zeros((0, 20, 20), dtype=np.complex128)
    out = np.zeros_like(empty)
    bbm.bandedmatmat(empty, empty.copy(), out, bw=1)
    suite.compare("empty batch (0, 20, 20)", out, np.matmul(empty, empty),
                  np.complex128)

    zero = np.zeros((1, 0, 0), dtype=np.complex128)
    for kwargs in ({"bw": 0}, {}):
        out = np.zeros_like(zero)
        bbm.bandedmatmat(zero, zero.copy(), out, **kwargs)
        suite.compare(f"0x0 matrix {kwargs or 'auto band'}", out,
                      np.matmul(zero, zero), np.complex128)
    suite.check("measure_band on 0x0", bbm.measure_band(zero) == (0, 0),
                str(bbm.measure_band(zero)))

    no = 20
    M = banded(no, 1, 1, rng)
    K = dense((1, no, no), rng)
    ref = np.matmul(M, K)

    readonly = np.zeros_like(M)
    readonly.flags.writeable = False
    expect_raises(suite, "read-only out raises",
                  lambda: bbm.bandedmatmat(M, K, readonly, bw=1))

    big_endian = M.astype(">c16"), K.astype(">c16")
    out = np.zeros((1, no, no), dtype=">c16")
    bbm.bandedmatmat(big_endian[0], big_endian[1], out, bw=1)
    suite.compare("big-endian operands and out", out, ref, np.complex128)

    out_native = np.zeros((1, no, no), dtype=np.complex128)
    bbm.bandedmatmat(big_endian[0], big_endian[1], out_native, bw=1)
    suite.compare("big-endian operands, native out", out_native, ref,
                  np.complex128)

    out_wide = np.zeros((1, no, no), dtype=np.complex128)
    M_single = M.astype(np.complex64)          # reference must use the same values
    bbm.bandedmatmat(M_single, K, out_wide, bw=1)
    suite.compare("complex64 M with complex128 out", out_wide,
                  np.matmul(M_single, K), np.complex128)


def test_call_patterns(suite, rng):
    """The exact call shapes ``nozand`` uses, including the worker's transposed one.

    Master (``nozand:503``)::

        bandedmatmat(Ht, tmp_sig, D_tmp_sig, Nblocks_min_banded, skip_bw)

    Worker (``nozand:1206``, only when ``_orthogonal == False``)::

        bandedmatmat(global_Ht[k_idx].transpose(0, 2, 1),
                     Sm1[k_idx].transpose(0, 2, 1), tmp_Ht,
                     Nblocks_min_banded, skip_bw)

    The worker passes *both* operands as transposed (non-contiguous) views, which
    is the one pattern the other sections do not reproduce exactly.
    """
    print("\n13. the exact nozand call patterns")
    for nk, no, lo, up in [(1, 150, 1, 1), (2, 120, 1, 1), (3, 96, 5, 5)]:
        H = banded(no, lo, up, rng, nk=nk)
        H = (H + H.conj().transpose(0, 2, 1)) / 2              # Hermitian, as Ht
        sig = banded(no, lo, up, rng, nk=nk)                    # tmp_sig
        sm1 = dense((nk, no, no), rng)                          # Sm1
        out = np.zeros_like(H)

        # master pattern: contiguous operands, positional 5-argument call
        bbm.bandedmatmat(H, sig, out, 5, False)
        suite.compare(f"master pattern NK={nk} NO={no}", out,
                      np.matmul(H, sig), np.complex128)

        # worker pattern: both operands as transposed views, positional call
        Ht_view = H.transpose(0, 2, 1)
        sm1_view = sm1.transpose(0, 2, 1)
        suite.check(f"worker operands are non-contiguous NK={nk}",
                    not Ht_view.flags["C_CONTIGUOUS"]
                    and not sm1_view.flags["C_CONTIGUOUS"])
        tmp_h = np.zeros((nk, no, no), dtype=np.complex128)
        bbm.bandedmatmat(Ht_view, sm1_view, tmp_h, 5, False)
        suite.compare(f"worker pattern NK={nk} NO={no}", tmp_h,
                      np.matmul(Ht_view, sm1_view), np.complex128)

        # and with skip_bw=True, which the same call sites pass when the band is
        # too wide to bother with
        out = np.zeros_like(H)
        bbm.bandedmatmat(H, sig, out, 5, True)
        suite.compare(f"master pattern skip_bw NK={nk}", out,
                      np.matmul(H, sig), np.complex128)


# --------------------------------------------------------------------------- #
# 13. Hermitian operands (the case nozand actually feeds the function)
# --------------------------------------------------------------------------- #


def hermitian_banded(no, bw, rng, nk=1, dtype=np.complex128, kind="generic"):
    """A genuinely Hermitian matrix with half-bandwidth ``bw``.

    Hermiticity forces ``lower == upper``, so a single ``bw`` describes the band.
    ``kind`` gives the flavours worth distinguishing: the plain random Hermitian
    matrix, one with a zero diagonal (off-diagonal coupling only), one that is
    purely imaginary off the diagonal (real antisymmetric times ``i``), and one
    with whole diagonals zeroed (holes, still Hermitian because the pairs are
    removed together).
    """
    mat = banded(no, bw, bw, rng, nk=nk)
    if kind == "imaginary":
        # i*A is Hermitian only for a *real* antisymmetric A: (iA)^H = i conj(A)
        real = mat.real - mat.real.transpose(0, 2, 1)
        mat = 1j * real
    else:
        mat = (mat + mat.conj().transpose(0, 2, 1)) / 2
    if kind == "zero diagonal":
        idx = np.arange(no)
        mat[..., idx, idx] = 0.0
    if kind == "holes" and bw:
        for d in range(1, bw + 1, 2):                   # drop every other pair
            idx = np.arange(max(0, -d), min(no, no - d))
            mat[..., idx, idx + d] = 0.0
            idx = np.arange(max(0, -d), min(no, no - d))
            mat[..., idx + d, idx] = 0.0
    mat = mat.astype(dtype)
    scale = np.abs(mat).max()
    residual = np.abs(mat - mat.conj().transpose(0, 2, 1)).max()
    assert residual <= 1e-6 * max(scale, 1.0), f"not Hermitian: {residual:.2e}"
    return mat


def test_hermitian(suite, rng, quick=False):
    """Hermitian operands, every band, every kernel, against ``np.matmul``.

    ``nozand`` multiplies two Hermitian matrices per RK stage (``Ht`` and the
    density matrix), so this is the production case.  It also checks the property
    the original implementation relies on: for Hermitian input the measured lower
    and upper bandwidths are equal.
    """
    print("\n14. Hermitian operands (the nozand case)")
    sizes = [1, 5, 17, 40, 97] if quick else [1, 2, 5, 17, 40, 97, 150, 257]
    bands = [0, 1, 2] if quick else [0, 1, 2, 3, 5, 10, 20]
    for no in sizes:
        for bw in bands:
            if bw >= no:
                continue
            H = hermitian_banded(no, bw, rng)
            lower, upper = bbm.measure_band(H)
            suite.check(f"Hermitian NO={no} bw={bw}: lower == upper",
                        lower == upper == bw, f"measured {lower}/{upper}")
            sigma = hermitian_banded(no, bw, rng)        # the density matrix
            for strategy in ("auto", "band_sum", "blocked", "plain"):
                out = np.zeros_like(H)
                bbm.bandedmatmat(H, sigma, out, bw=bw, strategy=strategy)
                suite.compare(f"Hermitian H@sigma NO={no} bw={bw} [{strategy}]",
                              out, np.matmul(H, sigma), np.complex128)

    # the flavours: zero diagonal, purely imaginary, holes, complex64, batches
    no = 64
    for kind in ("zero diagonal", "imaginary", "holes"):
        H = hermitian_banded(no, 4, rng, kind=kind)
        sigma = hermitian_banded(no, 4, rng)
        for strategy in ("auto", "band_sum", "blocked"):
            out = np.zeros_like(H)
            bbm.bandedmatmat(H, sigma, out, bw=4, strategy=strategy)
            suite.compare(f"Hermitian {kind} [{strategy}]", out,
                          np.matmul(H, sigma), np.complex128)
    H64 = hermitian_banded(no, 3, rng, dtype=np.complex64)
    s64 = hermitian_banded(no, 3, rng, dtype=np.complex64)
    out = np.zeros_like(H64)
    bbm.bandedmatmat(H64, s64, out, bw=3)
    suite.compare("Hermitian complex64", out, np.matmul(H64, s64), np.complex64)
    Hk = hermitian_banded(no, 2, rng, nk=3)
    sk = hermitian_banded(no, 2, rng, nk=3)
    out = np.zeros_like(Hk)
    bbm.bandedmatmat(Hk, sk, out, bw=2)
    suite.compare("Hermitian NK=3", out, np.matmul(Hk, sk), np.complex128)

    # a zero matrix and a diagonal Hermitian one are the degenerate limits
    zero = np.zeros((1, no, no), dtype=np.complex128)
    out = np.zeros_like(zero)
    bbm.bandedmatmat(zero, s64.astype(np.complex128), out, bw=0)
    suite.compare("Hermitian zero matrix", out,
                  np.matmul(zero, s64.astype(np.complex128)), np.complex128)


# --------------------------------------------------------------------------- #
# 15. the caches: per-call arguments and bounded memory
# --------------------------------------------------------------------------- #


def test_caching(suite, rng):
    """A cached plan must never override a per-call argument, and stay small.

    Both of these were real bugs: the plan cache keyed on (NO, band, dtypes,
    strategy) only, so a later ``min_nb`` or ``autotune_plans`` was silently
    ignored, and the scratch cache could pin up to eight ``out``-sized arrays.
    """
    print("\n15. caches honour per-call arguments and stay bounded")
    no = 96
    M = banded(no, 2, 2, rng)
    M[0, np.arange(no - 11), np.arange(11, no)] = 1.5          # real band 2/11
    K = dense((1, no, no), rng)
    ref = np.matmul(M, K)

    bbm.clear_cache()
    stats = []
    out = np.zeros_like(M)
    bbm.bandedmatmat(M, K, out, bw=(2, 11), min_nb=5, stats=stats)
    suite.compare("min_nb=5 first call", out, ref, np.complex128)
    stats_after = []
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), min_nb=10 ** 6,
                     stats=stats_after)          # no clear_cache on purpose
    suite.check("min_nb=10**6 honoured after a cached blocked plan",
                stats_after[-1]["strategy"] == "plain", str(stats_after[-1]))

    bbm.clear_cache()
    tuned = []
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), autotune_plans=True,
                     stats=tuned)
    model = []
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), autotune_plans=False,
                     stats=model)
    suite.check("autotune_plans=False honoured after an autotuned plan",
                model[-1]["autotuned"] is False, str(model[-1]))
    first = []
    bbm.bandedmatmat(M, K, np.zeros_like(M), bw=(2, 11), autotune_plans=False,
                     stats=first)
    suite.check("the model plan is reproducible",
                first[-1]["strategy"] == model[-1]["strategy"]
                and first[-1]["width"] == model[-1]["width"], str(first[-1]))

    scratch = bbm._scratch_like(np.zeros((1, 40, 40), dtype=np.complex128))
    other = bbm._scratch_like(np.zeros((1, 60, 60), dtype=np.complex128))
    suite.check("only one scratch buffer is held", scratch is not other)
    suite.check("the scratch buffer follows the newest shape",
                bbm._SCRATCH["key"][0] == (1, 60, 60), str(bbm._SCRATCH["key"]))
    bbm.clear_cache()
    suite.check("clear_cache releases the scratch buffer",
                bbm._SCRATCH["buf"] is None)


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--quick", action="store_true", help="small grids")
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="print every passing case too")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fuzz", type=int, default=None,
                        help="number of randomized cases (default 1500, 200 in --quick)")
    args = parser.parse_args(argv)

    suite = Suite(verbose=args.verbose)
    rng = np.random.default_rng(args.seed)
    bbm.clear_cache()

    test_systematic(suite, rng, args.quick)
    test_blocks(suite, rng, args.quick)
    test_patterns(suite, rng)
    test_batches(suite, rng)
    test_dtypes(suite, rng)
    test_out_layouts(suite, rng)
    test_guards_raises(suite, rng)
    test_guards_behaviour(suite, rng)
    test_measure_band(suite, rng)
    test_independent_refs(suite, rng)
    fuzz_cases = (args.fuzz if args.fuzz is not None
                  else (200 if args.quick else 1500))
    test_fuzz(suite, rng, fuzz_cases)
    if not args.quick:
        test_large(suite, rng)
    test_degenerate(suite, rng)
    test_call_patterns(suite, rng)
    test_hermitian(suite, rng, args.quick)
    test_caching(suite, rng)

    print(f"\n{suite.checks} checks, {len(suite.failures)} failure(s)")
    if suite.failures:
        print("\nfailures:")
        for failure in suite.failures:
            print("  " + failure)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())

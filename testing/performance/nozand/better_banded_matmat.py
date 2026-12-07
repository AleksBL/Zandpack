#!/usr/bin/env python3
"""A faster replacement for ``Zandpack.banded_matrix_funcs.bandedmatmat``.

What the original costs
-----------------------
``bandedmatmat(M, K, out, min_nb, skip_bw)`` computes ``out = M @ K`` for a
batched banded ``M`` with ``NO // bw`` block products, and on every call it

1. re-measures the band with ``scipy.linalg.bandwidth(M)`` -- a compiled nonzero
   scan of ``M`` (~45 us at NO=150, ~580 us at NO=600), although only the values
   change between calls, never the pattern.  ``measure_band`` below uses that same
   SciPy routine when it is importable (so the cost matches the original) and an
   exact numpy scan of the occupancy mask otherwise;
2. rebuilds the block index arrays with ``array_split`` + three ``hstack`` per
   block (82 000 ``hstack`` calls in a six-step profile run of ``nozand``);
3. gathers ``M[..., rows[:, None], cols[None, :]]`` and ``K[..., cols, :]`` by
   *fancy* indexing -- a copy through an index array per block, and the same on
   the way back into ``out``;
4. runs one Python iteration per block, so a tridiagonal matrix (bw=1) means
   ``NO`` iterations of four numpy calls on a 1x3 sliver.

Its gate ``nblocks < min_nb`` puts a ceiling on the bandwidth but no floor, so it
*always* takes the blocked path for narrow bands -- exactly where blocking is
worthless.  Measured at NO=150: bw=1 -> 2.9x slower than ``np.matmul``, bw=3 ->
1.2x slower, bw=10 -> 1.3x faster, bw=30 -> 1.15x faster.

What this module does instead
-----------------------------
Two kernels and a dispatch that is chosen by measurement.

``banded_band_sum``
    ``M @ K`` as the sum over the ``lo+up+1`` diagonals of ``M``:
    ``out[i, :] += M[i, i+d] * K[i+d, :]``.  The loop is as long as the *band*,
    not as long as the matrix; every access is a contiguous slice pair, the
    diagonals are read as strided views (``np.diagonal``), and one per-call
    scratch buffer replaces a temporary per offset.  Right kernel for very
    narrow bands and near-diagonal matrices.

``banded_blocked``
    The block idea done properly: boundaries come from a cached plan keyed by
    ``(NO, lo, up, nblocks)``, the blocks are basic slices (views, no index
    arrays), and the product is written into the ``out`` slice in place when the
    dtypes allow.  The block width is a free parameter, *not* pinned to ``bw`` as
    in the original: a block only has to be wide enough for a BLAS call to pay.

``bandedmatmat``
    Signature-compatible drop-in with three additions: ``bw`` (supply the band if
    you know it -- the caller usually does), ``autotune`` (time the two or three
    plausible plans once per shape and cache the winner) and ``strategy`` to pin
    a plan for a run that has to be reproducible.

Correctness
-----------
* The band is ``max(lower, upper)``.  The original keeps only the *lower* one,
  which silently truncates the upper band of a non-symmetric matrix -- verified
  in ``bandedmat_bench/``: a 2-12 band at NO=120 is 84 % wrong there.
* ``bw = 0`` (diagonal ``M``) is handled explicitly.  The original computes
  ``NO // 0``, emits a RuntimeWarning and falls back only because the result
  happens to be 0.
* ``out`` must not overlap ``M`` or ``K`` (the banded kernels read their
  operands while writing); ``np.matmul`` promises nothing about aliasing either,
  so this is checked rather than assumed.
* A caller-supplied ``bw`` is verified against the matrix once per
  ``(shape, dtype, band)`` and a promise that does not cover the real band raises
  instead of silently truncating -- that is the failure mode of the original.

Cost of the bookkeeping
-----------------------
``measure_band`` is O(NO^2) (a scan, SciPy's compiled one when available), so a
caller in an inner loop should pass ``bw``.  Dependencies: numpy, plus SciPy
*optionally* -- without SciPy the module still imports and measures exactly.  Autotuning costs a few calls per distinct ``(NO, band, dtype)``, once;
it is skipped automatically when a single plain product already costs more than
``AUTOTUNE_MAX_US`` (there the compute dominates and the model is reliable).

Usage
-----
    from better_banded_matmat import bandedmatmat
    bandedmatmat(Ht, sigma, out)                       # band measured
    bandedmatmat(Ht, sigma, out, bw=H0_bandwidth)      # band known: fastest
    bandedmatmat(Ht, sigma, out, strategy="blocked")   # pinned, deterministic
"""

from __future__ import annotations

import time

import numpy as np

try:                                   # SciPy's compiled early-exit scan is ~2x
    from scipy.linalg import bandwidth as _scipy_bandwidth   # faster than ours;
except ImportError:                    # it is optional, the numpy path is exact
    _scipy_bandwidth = None

__all__ = [
    "bandedmatmat",
    "banded_band_sum",
    "banded_blocked",
    "measure_band",
    "plan_size",
    "candidate_plans",
    "choose_strategy",
    "resolve_plan",
    "check_band",
    "apply_plan",
    "predict_us",
    "autotune",
    "clear_cache",
]

# --------------------------------------------------------------------------- #
# Tuning constants (calibrated in bandedmat_bench/, see README there)
# --------------------------------------------------------------------------- #

#: Above ``(lo+up)/NO`` the matrix is nearly dense and one plain matmul wins.
PLAIN_FRACTION = 0.50

#: Never cut blocks narrower than this many rows.
MIN_BLOCK_WIDTH = 8

#: Bound on the number of Python-level block iterations per call.
MAX_BLOCKS = 96

#: Cost-model constants: effective GFLOP/s (complex) for the matmul paths and an
#: effective GB/s for the streaming kernels, fitted to bandedmat_bench at
#: NO = 50..1000, band = 0..100 on one core of this machine.  They only have to
#: rank plans correctly, not to predict absolute times.
G_PLAIN = 55.0
G_BLOCK_BASE, G_BLOCK_SLOPE, G_BLOCK_MAX = 20.0, 0.40, 55.0
MEM_GBS = 30.0
MEM_HALF_NO = 1200.0

#: Autotune only while one plain product is cheaper than this (microseconds).
AUTOTUNE_MAX_US = 20_000.0

_PLAN_CACHE = {}
_PLAN_CACHE_MAX = 64
_CHOICE_CACHE = {}
_VERIFIED = set()
_SCRATCH = {"key": None, "buf": None}


def clear_cache():
    """Drop the cached block plans, scratch buffers and autotuned choices."""
    _PLAN_CACHE.clear()
    _CHOICE_CACHE.clear()
    _VERIFIED.clear()
    _SCRATCH["key"], _SCRATCH["buf"] = None, None


# --------------------------------------------------------------------------- #
# Band detection and block planning
# --------------------------------------------------------------------------- #


def measure_band(M):
    """Exact ``(lower, upper)`` bandwidth of a batched matrix.

    ``scipy.linalg.bandwidth`` calls ``np.nonzero`` on the complex array and
    builds index arrays from the result.  Working on the boolean occupancy mask
    instead keeps the same O(NO^2) scan but with one byte per element and no
    index arrays: ``argmax`` gives the first/last occupied column of every row.
    """
    no = M.shape[-1]
    if no == 0 or M.size == 0:      # 0x0 matrix, or an empty batch (0, NO, NO)
        return 0, 0
    if _scipy_bandwidth is not None:
        try:                                       # raises TypeError for float16
            lower, upper = _scipy_bandwidth(M)
        except TypeError:
            pass                                   # fall through to the numpy scan
        else:                                      # ndarray.max() avoids np.max
            return (int(lower.max()) if np.ndim(lower) else int(lower),
                    int(upper.max()) if np.ndim(upper) else int(upper))
    occupied = M != 0
    row = np.arange(no)
    first = occupied.argmax(axis=-1)
    last = no - 1 - occupied[..., ::-1].argmax(axis=-1)
    used = occupied.any(axis=-1)                       # rows that are not empty
    if not used.any():
        return 0, 0
    lower = int(np.max((row - first)[used]))
    upper = int(np.max((last - row)[used]))
    return max(lower, 0), max(upper, 0)


def plan_size(no, lo, up, width=None):
    """Number of blocks for a band ``(lo, up)``.

    ``width`` is the block height in rows, defaulting to ``max(MIN_BLOCK_WIDTH,
    lo+up)`` -- about one band wide.  Deliberately *not* ``NO // bw`` as in the
    original: the block only has to be wide enough for a BLAS call to pay, and a
    wider block costs more flops than it saves in per-block overhead.
    """
    if width is None:
        width = max(MIN_BLOCK_WIDTH, lo + up)
    width = max(1, min(int(width), no))
    return max(1, min(-(-no // width), MAX_BLOCKS))    # ceiling division


def block_plan(no, lo, up, n_blocks):
    """Cached ``(row slice, column slice)`` pairs for the blocked product.

    The plan depends only on the *shape* of the problem, never on the values, so
    it is built once and reused -- this removes the per-call ``array_split`` /
    ``hstack`` work of the original.  For the rows of a block, the columns that
    can contribute are ``[r0 - lo, r1 + up)``, one contiguous slice.
    """
    key = (no, lo, up, n_blocks)
    plan = _PLAN_CACHE.get(key)
    if plan is not None:
        return plan
    edges = np.linspace(0, no, n_blocks + 1).astype(int)
    plan = []
    for k in range(n_blocks):
        r0, r1 = int(edges[k]), int(edges[k + 1])
        if r1 > r0:
            plan.append((slice(r0, r1),
                         slice(max(0, r0 - lo), min(no, r1 + up))))
    if len(_PLAN_CACHE) >= _PLAN_CACHE_MAX:
        _PLAN_CACHE.clear()
    _PLAN_CACHE[key] = plan
    return plan


def _scratch_like(out):
    """Reusable work buffer for the diagonal kernel (one allocation, not 2*span).

    Only the most recent buffer is kept: several shapes in flight would otherwise
    pin one ``out``-sized complex array each (16 MB apiece at NO=1000), which is a
    lot of memory for an MPI rank to hold for a scratch pad.
    """
    key = (out.shape, out.dtype.str)
    if _SCRATCH.get("key") != key:
        _SCRATCH["key"] = key
        _SCRATCH["buf"] = np.empty(out.shape, dtype=out.dtype)
    return _SCRATCH["buf"]


# --------------------------------------------------------------------------- #
# Kernels
# --------------------------------------------------------------------------- #


def banded_band_sum(M, K, out, lo, up):
    """``out = M @ K`` as a sum over the ``lo + up + 1`` diagonals of ``M``.

    ``out[i, :] = sum_{d=-lo..up} M[i, i+d] * K[i+d, :]``.  Each offset is one
    broadcast multiply-add over a contiguous pair of slices, so the loop length
    is the band width and the traffic is ``(2 + 3*(lo+up)) * NO^2`` elements.
    """
    no = M.shape[-1]
    np.multiply(K, np.diagonal(M, offset=0, axis1=-2, axis2=-1)[..., None], out=out)
    if lo + up == 0:
        return out
    buf = _scratch_like(out)
    for d in range(1, min(up, no - 1) + 1):            # M[i, i+d] * K[i+d, :]
        dia = np.diagonal(M, offset=d, axis1=-2, axis2=-1)
        np.multiply(K[..., d:, :], dia[..., None], out=buf[..., :-d, :])
        np.add(out[..., :-d, :], buf[..., :-d, :], out=out[..., :-d, :])
    for e in range(1, min(lo, no - 1) + 1):            # M[i, i-e] * K[i-e, :]
        dia = np.diagonal(M, offset=-e, axis1=-2, axis2=-1)
        np.multiply(K[..., :-e, :], dia[..., None], out=buf[..., e:, :])
        np.add(out[..., e:, :], buf[..., e:, :], out=out[..., e:, :])
    return out


def banded_blocked(M, K, out, lo, up, n_blocks):
    """``out = M @ K`` by block products on slices instead of index arrays.

    Both operands go to ``np.matmul`` as views and the result is written into the
    matching slice of ``out`` -- in place when ``out`` is C-contiguous and the
    dtypes match (the case in ``nozand``), which avoids the block temporary.
    """
    direct = (out.flags["C_CONTIGUOUS"]
              and out.dtype == np.result_type(M.dtype, K.dtype))
    for rows, cols in block_plan(M.shape[-1], lo, up, n_blocks):
        if direct:
            np.matmul(M[..., rows, cols], K[..., cols, :], out=out[..., rows, :])
        else:
            out[..., rows, :] = np.matmul(M[..., rows, cols], K[..., cols, :])
    return out


# --------------------------------------------------------------------------- #
# Planning: cost model, candidates, autotune
# --------------------------------------------------------------------------- #


def predict_us(strategy, width, no, lo, up):
    """Rough cost of one plan in microseconds, fitted to ``bandedmat_bench/``.

    ``band_sum`` and ``blocked`` stream, so they scale with memory bandwidth;
    ``plain`` scales with flops.  Used only to rank plans.
    """
    span = lo + up
    bw_mem = max(12.0, MEM_GBS / (1.0 + no / MEM_HALF_NO))        # GB/s
    if strategy == "plain":
        return 8.0 * no ** 3 / (G_PLAIN * 1e3)
    if strategy == "band_sum":
        return (2 + 3 * span) * no * no * 16 / (bw_mem * 1e3)
    n_blocks = plan_size(no, lo, up, width)
    gflops = min(G_BLOCK_MAX, G_BLOCK_BASE + G_BLOCK_SLOPE * width)
    # per block: 8*w*(w+span)*NO flops; times n_blocks -> 8*NO^2*(w+span)
    flops_us = 8.0 * no * no * (width + span) / (gflops * 1e3)
    traffic_us = n_blocks * (width + span + width) * no * 16 / (bw_mem * 1e3)
    return n_blocks * 2.0 + flops_us + traffic_us


def candidate_plans(no, lo, up, min_nb=1):
    """``(strategy, width)`` pairs that could be optimal for this band.

    ``min_nb`` is the original function's rule -- "if the band does not divide
    into at least this many blocks, blocking is not worth it" -- and is honoured
    here as a filter on the blocked candidates so the parameter keeps its meaning
    for callers that tuned it (``nozand`` passes ``k0nfig.N_blocks_min``, 5).
    """
    plans = [("plain", 0)]
    if lo + up <= 0.5 * no:
        plans.append(("band_sum", 0))
    # a block one half-band wide leaves a window of (w + lo + up) ~= 2*bw for
    # w == bw, i.e. the same waste as the original's +/-1 block window
    half = max(lo, up, 1)
    widths = {max(MIN_BLOCK_WIDTH, lo + up)}                  # the default
    widths |= {max(MIN_BLOCK_WIDTH, mult * half) for mult in (1, 2, 4)}
    for width in sorted(widths):
        width = min(width, no)
        if plan_size(no, lo, up, width) >= max(2, min_nb):
            plans.append(("blocked", width))
    return plans


def choose_strategy(no, lo, up, min_nb=5):
    """Plan chosen by the cost model: deterministic, no measurement."""
    if (lo + up) / no > PLAIN_FRACTION:
        return "plain", 0
    plans = candidate_plans(no, lo, up, min_nb)
    return min(plans, key=lambda plan: predict_us(plan[0], plan[1], no, lo, up))


def apply_plan(plan, M, K, out, lo, up):
    """Execute one ``(strategy, width)`` plan."""
    strategy, width = plan
    if strategy == "plain":
        return np.matmul(M, K, out=out)
    if strategy == "band_sum":
        return banded_band_sum(M, K, out, lo, up)
    return banded_blocked(M, K, out, lo, up,
                          plan_size(M.shape[-1], lo, up, width))


def autotune(M, K, out, lo, up, n_calls=3, budget_us=AUTOTUNE_MAX_US,
             min_nb=1):
    """Time the candidate plans once and return the fastest.

    The candidates differ by more than 2x depending on ``(NO, band)`` and on the
    machine, which is what a fixed threshold cannot capture.  Two calls per
    candidate separate them; the result is cached by shape, so a loop pays this
    once.  The caller's ``out`` is overwritten, which is harmless (it is the
    destination of the product anyway).
    """
    no = M.shape[-1]
    plans = candidate_plans(no, lo, up, min_nb)
    if len(plans) == 1:
        return plans[0], 0.0
    # measure the predicted-best plan first: the budget cut below can then only
    # stop candidates that were unlikely to win anyway.  (Measuring in definition
    # order let the budget run out on a hopeless candidate -- band_sum on a wide
    # band -- before the block product was ever tried.)
    plans.sort(key=lambda plan: predict_us(plan[0], plan[1], no, lo, up))
    # the block decomposition the original derived (block width ~ one band) is
    # always measured, never pruned: that is what makes "no worse than the old
    # function" structural instead of a coincidence of the cost model
    legacy_width = max(MIN_BLOCK_WIDTH, max(lo, up, 1))
    best, best_us, spent = plans[0], np.inf, 0.0
    for plan in plans:
        predicted = predict_us(plan[0], plan[1], no, lo, up)
        is_legacy = plan[0] == "blocked" and plan[1] == legacy_width
        if (not is_legacy and best_us < np.inf
                and predicted > max(3.0 * best_us, best_us + 2000.0)):
            continue                                          # cannot plausibly win
        apply_plan(plan, M, K, out, lo, up)                   # warm-up
        us = np.inf
        for _ in range(n_calls):                              # min: least noisy
            t0 = time.perf_counter()
            apply_plan(plan, M, K, out, lo, up)
            us = min(us, (time.perf_counter() - t0) * 1e6)
        spent += us
        if us < best_us * 0.97:                               # 3 % hysteresis
            best, best_us = plan, us
        if spent > budget_us and best_us < np.inf:
            break
    return best, spent


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #


def check_band(M, lo, up):
    """Check a caller-supplied band against the matrix, once per shape.

    ``bw`` is a promise: if it is smaller than the real band, the kernels drop
    entries and return a silently wrong array -- the very failure mode of the
    original implementation.  Scanning ``M`` is O(NO^2), so the check is done on
    the first call for a given ``(shape, dtype, band)`` and remembered.  A caller
    that swaps in a matrix with a *wider* band but the same shape must call
    ``clear_cache()`` so the promise is checked again -- passing
    ``verify_band=False`` would only hide the problem.
    """
    key = (M.shape, M.dtype.str, lo, up)
    if key in _VERIFIED:
        return
    real_lo, real_up = measure_band(M)
    if real_lo > lo or real_up > up:
        short = [f"lower by {real_lo - lo}" if real_lo > lo else "",
                 f"upper by {real_up - up}" if real_up > up else ""]
        raise ValueError(
            f"supplied band ({lo}, {up}) does not cover the matrix's actual "
            f"band ({real_lo}, {real_up}) -- " + " and ".join(s for s in short if s)
            + "; the banded kernels would silently drop those entries. Pass the "
              "real band, omit bw, or pass verify_band=False if the pattern is "
              "known to be handled upstream.")
    _VERIFIED.add(key)


def resolve_plan(M, K, out, lo, up, strategy="auto", min_nb=5,
                 autotune_plans=True):
    """Cached ``((strategy, width), autotuned)`` for this problem shape.

    The lookup is what makes the dispatch free after the first call: the plan
    depends on ``(NO, band, dtypes, strategy)`` only, and that does not change
    inside a propagation loop.
    """
    # every argument that can change the plan is part of the key: leaving
    # min_nb/autotune_plans out made a later call silently reuse the first
    # call's settings (found by a cache-reuse test)
    key = (M.shape[-1], lo, up, M.dtype.str, out.dtype.str, strategy,
           int(min_nb), bool(autotune_plans))
    plan = _CHOICE_CACHE.get(key)
    if plan is not None:
        return plan, False
    tuned = False
    if strategy != "auto":
        plan = (strategy, max(MIN_BLOCK_WIDTH, lo + up))
    elif (autotune_plans
          and predict_us("plain", 0, M.shape[-1], lo, up) <= AUTOTUNE_MAX_US):
        plan, _ = autotune(M, K, out, lo, up, min_nb=min_nb)
        tuned = True
    else:
        plan = choose_strategy(M.shape[-1], lo, up, min_nb)
    if len(_CHOICE_CACHE) >= 64:
        _CHOICE_CACHE.clear()
    _CHOICE_CACHE[key] = plan
    return plan, tuned


def _parse_band(bw):
    """``bw`` as ``(lower, upper)``; a scalar is read as a symmetric band."""
    if bw is None:
        return 0, 0
    if np.isscalar(bw):
        return int(bw), int(bw)
    return int(bw[0]), int(bw[1])


def _validate_operands(M, K, out):
    """Shape, batch and aliasing checks for one call.

    The banded kernels read ``M`` and ``K`` while writing ``out``, so any overlap
    between the destination and an operand corrupts the result; ``np.matmul``
    promises nothing about aliasing either, so this is checked, not assumed.
    """
    if out.shape != M.shape or K.shape[-2] != M.shape[-1]:
        raise ValueError(f"incompatible shapes: M{M.shape}, K{K.shape}, "
                         f"out{out.shape}")
    if K.shape[:-2] != M.shape[:-2]:
        raise ValueError(f"batch shapes differ: M{M.shape}, K{K.shape}")
    for name, operand in (("M", M), ("K", K)):
        if np.may_share_memory(out, operand):
            raise ValueError(f"out overlaps {name}: pass a separate output "
                             "array, the banded kernels read their operands "
                             "while writing the destination")


def bandedmatmat(M, K, out, min_nb=5, skip_bw=False, bw=None,
                 strategy="auto", autotune_plans=True, verify_band=True,
                 stats=None):
    """Drop-in replacement for ``Zandpack.banded_matrix_funcs.bandedmatmat``.

    Parameters
    ----------
    M, K : ndarray
        Batched matrices ``(..., NO, NO)`` with the same leading shape; ``M``
        banded with at most ``bw`` off-diagonal entries per row.
    out : ndarray
        Destination, shape of ``M``, dtype of the product.
    min_nb : int
        API compatibility: a planned block count below this is treated as "not
        worth blocking" and one plain product is done.
    skip_bw : bool
        Force the plain product (the caller's own "not worth it" decision).
    bw : int or (int, int), optional
        The band, when the caller knows it (``nozand`` derives it from ``H0``
        once).  A scalar is read as a symmetric band.  Omitting it costs a scan
        of ``M`` on every call, which at NO >= 300 is comparable to the product.
    strategy : {"auto", "band_sum", "blocked", "plain"}
        Pin a kernel (``"blocked"`` uses the model's block width) instead of
        letting the dispatch choose.
    autotune_plans : bool
        Measure the candidates once per ``(NO, band, dtypes)`` and cache the
        winner.  Skipped automatically when one plain product already costs more
        than ``AUTOTUNE_MAX_US``.
    stats : list, optional
        If given, receives a dict describing the plan used (for tests/logging).
    """
    _validate_operands(M, K, out)
    lo, up = _parse_band(bw)

    if skip_bw or strategy == "plain":
        np.matmul(M, K, out=out)
        if stats is not None:
            stats.append({"strategy": "plain", "width": 0, "autotuned": False})
        return None                       # the original returns None; match it
    if bw is None:
        lo, up = measure_band(M)
    elif verify_band:
        # independent of the plan: whether a plan happens to be "plain" depends on
        # autotuning (i.e. on timing), so hanging the check on it would make the
        # guard non-deterministic.  Once per (shape, dtype, band) is enough.
        check_band(M, lo, up)

    plan, tuned = resolve_plan(M, K, out, lo, up, strategy, min_nb,
                               autotune_plans)
    apply_plan(plan, M, K, out, lo, up)
    if stats is not None:
        stats.append({"strategy": plan[0], "width": plan[1], "autotuned": tuned})
    return None                           # the original returns None; match it


# --------------------------------------------------------------------------- #
# Embedded self-test (numpy only, so the module is verifiable on its own)
# --------------------------------------------------------------------------- #


def _selftest_products(rng, cases):
    """Random banded products against np.matmul; returns (checks, failures)."""
    checks = failures = 0
    for _ in range(cases):
        no = int(rng.integers(1, 61))
        lo, up = int(rng.integers(0, no)), int(rng.integers(0, no))
        nk = int(rng.choice([1, 2]))
        mat = np.zeros((nk, no, no), dtype=np.complex128)
        for d in range(-lo, up + 1):
            idx = np.arange(max(0, -d), min(no, no - d))
            if idx.size:
                mat[..., idx, idx + d] = (rng.standard_normal((nk, idx.size))
                                          + 1j * rng.standard_normal((nk, idx.size)))
        other = (rng.standard_normal((nk, no, no))
                 + 1j * rng.standard_normal((nk, no, no)))
        out = np.zeros_like(mat)
        bandedmatmat(mat, other, out, bw=(lo, up))
        ref = np.matmul(mat, other)
        err = float(np.abs(out - ref).max() / max(np.abs(ref).max(), 1e-300))
        checks += 1
        if err > 1e-12:
            failures += 1
            print(f"  FAIL NO={no} band={lo}-{up} NK={nk}: rel.err={err:.2e}")
    return checks, failures


def _selftest_guards():
    """The contract checks; returns (checks, failures)."""
    # NO large enough that the banded path is actually used: for a band that is a
    # large fraction of NO the dispatcher takes a plain matmul, where a wrong
    # band promise cannot truncate anything and the check is (rightly) skipped
    no = 64
    mat = np.zeros((1, no, no), dtype=np.complex128)
    mat[0, np.arange(no - 9), np.arange(9, no)] = 1.0        # band (0, 9)
    other = np.ones((1, no, no), dtype=np.complex128)
    checks = failures = 0

    def must_raise(name, call):
        nonlocal checks, failures
        checks += 1
        try:
            call()
            failures += 1
            print(f"  FAIL {name}: did not raise")
        except ValueError:
            pass

    must_raise("too small band",
               lambda: bandedmatmat(mat, other, np.zeros_like(mat), bw=2))
    must_raise("swapped band",
               lambda: bandedmatmat(mat, other, np.zeros_like(mat), bw=(9, 0)))
    for name, target in (("out aliases M", "M"), ("out aliases K", "K")):
        if target == "M":
            alias = mat.copy()
            must_raise(name, lambda: bandedmatmat(alias, other, alias, bw=9))
        else:
            alias = other.copy()
            must_raise(name, lambda: bandedmatmat(mat, alias, alias, bw=9))
    return checks, failures


def _selftest(cases=12, seed=0):
    """Check the module against ``np.matmul`` without any external help.

    The exhaustive suite lives in ``bandedmat_bench/`` and needs scipy for two of
    its references; this is the portable subset that runs with numpy alone, so a
    copy of this file can still be verified after being moved.

    Usage: ``python better_banded_matmat.py`` (exit code 0 = all checks pass).
    """
    rng = np.random.default_rng(seed)
    checks, failures = _selftest_products(rng, cases)
    more_checks, more_failures = _selftest_guards()
    checks += more_checks
    failures += more_failures
    print(f"better_banded_matmat selftest: {checks} checks, {failures} failure(s)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())

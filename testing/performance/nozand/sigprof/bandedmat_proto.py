#!/usr/bin/env python3
"""Candidate replacements for ``Zandpack.banded_matrix_funcs.bandedmatmat``.

Nothing here is imported by the package; this is a measurement bed for the
proposal in ``PROPOSAL.md``.  The point is to keep the *semantics* of
``out = M @ K`` for a banded ``M`` (batched over leading axes) while removing
what the current implementation pays for on every call:

  1. ``scipy.linalg.bandwidth(M)``  -- a full ``nonzero`` scan of ``M`` (~65 us
     at NO=150), even though the caller already knows the band and ``M`` only
     changes values between calls, never its sparsity pattern;
  2. ``np.array_split`` + ``np.hstack`` -- the index arrays are rebuilt from
     scratch on every call (3 per block, ~82 000 calls in a 6-step profile run);
  3. fancy indexing ``M[..., rows[:, None], cols[None, :]]`` and the same for
     ``K`` -- each block copies data through an index array instead of taking a
     view;
  4. one Python-level iteration per 1 block, i.e. up to ``NO`` iterations when
     the bandwidth is 1, each doing four numpy calls on a sliver.

Two alternative kernels are provided:

``banded_blocked``
    Basic-slice views instead of fancy indexing, cached block plan, one
    ``matmul`` per block.  Keeps the block idea, removes 1-3.

``banded_band_sum``
    Writes ``M @ K`` as the sum over its ``2*bw+1`` diagonals, i.e. a sequence of
    memory-bound row updates of the full ``K``.  When the band is narrow this is
    the cheapest thing possible: ``(2*bw+1) * 3 * NO^2`` bytes of traffic and no
    per-block Python overhead, so it does not care how narrow the band is --
    exactly the regime where blocking collapses into slivers.

``bandedmatmat_v2``
    Drops in for the current signature, adds an optional ``bw`` (the caller has
    it) and picks between the three strategies from a measured crossover table.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import bandwidth

# Measured crossovers (see bandedmat_bench.py): below this half-bandwidth the
# diagonal expansion wins, above it the blocked product wins, and once the band
# is a sizeable fraction of the matrix plain matmul wins outright.
BAND_SUM_MAX_BW = 8        # bw <= 8      -> diagonal expansion
BLOCKED_MIN_BLOCK = 12     # block width  -> blocked product
PLAIN_MIN_FRACTION = 0.35  # bw/NO above  -> plain matmul (band nearly dense)

_PLAN_CACHE = {}


def get_band(M):
    """Half-bandwidth of a batched matrix, as ``int``, both sides.

    ``scipy.linalg.bandwidth`` returns the lower and upper bandwidth per matrix;
    the current implementation keeps only the lower one, which silently drops
    the upper band whenever the two differ (harmless for the Hermitian matrices
    of ``nozand``, wrong in general).
    """
    lower, upper = bandwidth(M)
    return int(max(np.max(lower), np.max(upper)))


def block_plan(no, bw, n_blocks):
    """Cached ``(row_slice, col_slice)`` pairs for the blocked product.

    Built once per ``(no, bw, n_blocks)`` and reused: the sparsity pattern of the
    matrix does not change from one call to the next, only its values.
    """
    key = (no, bw, n_blocks)
    plan = _PLAN_CACHE.get(key)
    if plan is None:
        edges = np.linspace(0, no, n_blocks + 1).astype(int)
        plan = [((edges[k], edges[k + 1]),
                 (max(0, edges[k] - bw), min(no, edges[k + 1] + bw)))
                for k in range(n_blocks)]
        plan = [entry for entry in plan if entry[0][1] > entry[0][0]]
        _PLAN_CACHE[key] = plan
    return plan


def banded_blocked(M, K, out, bw, n_blocks):
    """``out = M @ K`` by block products on contiguous views (no index arrays)."""
    for (r0, r1), (c0, c1) in block_plan(M.shape[-1], bw, n_blocks):
        # np.matmul cannot write into a strided view, so the block result is
        # assigned afterwards; the assignment is a view, not a copy through an
        # index array, and the temporary is the block, not the whole matrix.
        out[..., r0:r1, :] = np.matmul(M[..., r0:r1, c0:c1], K[..., c0:c1, :])
    return out


def banded_band_sum(M, K, out, bw, scratch=None):
    """``out = M @ K`` as the sum over the ``2*bw+1`` diagonals of ``M``.

    For a half-bandwidth ``bw``: ``out[i, :] = sum_d M[i, i+d] * K[i+d, :]``.
    Each offset ``d`` is one broadcast multiply-add over the whole matrix, so the
    loop is ``2*bw+1`` iterations long (not ``NO``), every read and write is
    contiguous, and the arithmetic is ``(2*bw+1) * NO^2`` instead of ``NO^3``.
    """
    no = M.shape[-1]
    idx = np.arange(no)
    if scratch is None:
        scratch = np.empty_like(out)
    np.multiply(K, M[..., idx, idx][..., None], out=out)
    for d in range(1, bw + 1):
        if d >= no:
            break
        head = slice(0, no - d)               # rows 0 .. NO-d-1
        tail = slice(d, no)                   # rows d .. NO-1
        lo_diag = M[..., idx[head], idx[tail]]        # M[i, i+d]
        hi_diag = M[..., idx[tail], idx[head]]        # M[i+d, i]
        np.multiply(K[..., tail, :], lo_diag[..., None], out=scratch[..., head, :])
        np.add(out[..., head, :], scratch[..., head, :], out=out[..., head, :])
        np.multiply(K[..., head, :], hi_diag[..., None], out=scratch[..., tail, :])
        np.add(out[..., tail, :], scratch[..., tail, :], out=out[..., tail, :])
    return out


def choose_strategy(no, bw):
    """Which kernel to use for ``(no, bw)`` -- from the measured crossovers."""
    if bw <= BAND_SUM_MAX_BW:
        return "band_sum"
    n_blocks = max(1, no // bw)
    block = no / n_blocks
    if bw / no > PLAIN_MIN_FRACTION or block < BLOCKED_MIN_BLOCK:
        return "plain"
    return "blocked"


def bandedmatmat_v2(M, K, out, min_nb=5, skip_bw=False, bw=None, stats=None):
    """Drop-in replacement for ``bandedmatmat`` with a measured strategy choice.

    ``bw`` should be supplied by the caller when it is known (``nozand`` computes
    it once from ``H0``); otherwise it is measured, which costs a full scan of
    ``M``.  ``stats`` optionally receives the chosen strategy for inspection.
    """
    no = M.shape[-1]
    if skip_bw:
        strategy = "plain"
    else:
        band = get_band(M) if bw is None else int(bw)
        strategy = choose_strategy(no, band)
    if stats is not None:
        stats.append(strategy)
    if strategy == "plain":
        np.matmul(M, K, out=out)
    elif strategy == "band_sum":
        banded_band_sum(M, K, out, band)
    else:
        banded_blocked(M, K, out, band, max(1, no // band))
    return out

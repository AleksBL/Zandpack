#!/usr/bin/env python3
"""Does ``bandedmatmat`` actually pay off, and at which bandwidth?

``bandedmatmat`` splits ``M @ K`` into ``NO // bandwidth`` block products,
rebuilding the index arrays for every block on every call.  That is a win when
the blocks are large, and a loss when the bandwidth is so narrow that the blocks
degenerate into 1x3 slivers: the numpy call overhead then dominates the
arithmetic.

The synthetic chain used for the SIGMA profile has bandwidth 1 (a 1D
nearest-neighbour Hamiltonian), which is the worst case for this routine.  This
script measures the same routine over a range of bandwidths so the profile's
"Commutator for sigma" share can be read with the right caveat in mind, and so
the crossing point is known rather than guessed.

Usage
    python banded_vs_plain.py            # NO=150, bandwidths 1, 3, 10, 30, 75
    python banded_vs_plain.py --no 300 --repeat 15
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np

from Zandpack.banded_matrix_funcs import bandedmatmat

N_BLOCKS_MIN = 5          # Zandpack.k0nfig.N_blocks_min


def banded_matrix(no, bw, rng):
    """One batched matrix with bandwidth ``bw`` and O(1) entries."""
    mat = np.zeros((1, no, no), dtype=np.complex128)
    for offset in range(-bw, bw + 1):
        idx = np.arange(max(0, -offset), min(no, no - offset))
        mat[0, idx, idx + offset] = (rng.standard_normal(idx.size)
                                     + 1j * rng.standard_normal(idx.size))
    return mat


def time_op(fn, repeat=9, n_calls=16):
    """Median microseconds per call over ``repeat`` blocks."""
    fn()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        for _ in range(n_calls):
            fn()
        samples.append((time.perf_counter() - t0) / n_calls)
    return float(np.median(samples)) * 1e6


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no", type=int, default=150)
    parser.add_argument("--repeat", type=int, default=9)
    parser.add_argument("--bandwidths", nargs="+", type=int,
                        default=[1, 3, 10, 30, 75])
    args = parser.parse_args(argv)

    rng = np.random.default_rng(0)
    sig = (rng.standard_normal((1, args.no, args.no))
           + 1j * rng.standard_normal((1, args.no, args.no)))
    print(f"NO={args.no}  (blocked path needs {N_BLOCKS_MIN}+ blocks to be taken)")
    print(f"{'bw':>4} {'blocks':>7} {'banded us':>10} {'matmul us':>10} "
          f"{'ratio':>7}  verdict")
    for bw in args.bandwidths:
        h0 = banded_matrix(args.no, bw, rng)
        out = np.zeros_like(h0)
        nblocks = args.no // bw
        t_band = time_op(lambda: bandedmatmat(h0, sig, out, N_BLOCKS_MIN, False),
                         args.repeat)
        t_mm = time_op(lambda: np.matmul(h0, sig, out=out), args.repeat)
        assert np.allclose(out, h0 @ sig, atol=1e-6)
        verdict = "faster" if t_band < 0.97 * t_mm else (
            "slower" if t_band > 1.03 * t_mm else "parity")
        print(f"{bw:>4} {nblocks:>7} {t_band:>10.1f} {t_mm:>10.1f} "
              f"{t_band / t_mm:>6.2f}x  {verdict}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

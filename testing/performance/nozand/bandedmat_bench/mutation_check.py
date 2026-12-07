#!/usr/bin/env python3
"""Mutation test: does the exhaustive suite actually catch a broken kernel?

A test suite that never fails proves nothing.  This installs deliberately broken
variants of the implementation's parts (one at a time), runs the *real* sections
of ``test_exhaustive.py`` against them, and requires that the suite reports at
least one failure for each.  A "MISSED" line means the suite has a hole where
that class of bug could hide.

The module is restored after every mutant; nothing is written to disk.

Usage
    python mutation_check.py
"""

from __future__ import annotations

import argparse
import contextlib
import io
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import better_banded_matmat as bbm
import test_exhaustive as te


# --------------------------------------------------------------------------- #
# Mutants: each one is a plausible implementation bug
# --------------------------------------------------------------------------- #


def mutant_short_diagonal(original):
    """The diagonal kernel stops one diagonal early (misses a whole band)."""
    def wrapped(M, K, out, lo, up):
        return original(M, K, out, lo, max(up - 1, 0))
    return wrapped


def mutant_narrow_window(original):
    """The block kernel clips its column window one column short."""
    def wrapped(M, K, out, lo, up, n_blocks):
        direct = out.flags["C_CONTIGUOUS"]
        for rows, cols in bbm.block_plan(M.shape[-1], lo, up, n_blocks):
            bad = slice(cols.start, max(cols.start + 1, cols.stop - 1))
            if direct:
                np.matmul(M[..., rows, bad], K[..., bad, :], out=out[..., rows, :])
            else:
                out[..., rows, :] = np.matmul(M[..., rows, bad], K[..., bad, :])
        return out
    return wrapped


def mutant_lower_band_only(original):
    """The band is measured from the lower side only -- the original's bug."""
    def wrapped(M):
        lower, _upper = original(M)
        return lower, lower
    return wrapped


def mutant_no_band_check(original):
    """A band promise that is too small is accepted silently."""
    def wrapped(M, lo, up):
        return None
    return wrapped


def mutant_swapped_kernel_arguments(original):
    """lo and up are swapped when handing them to the kernel."""
    def wrapped(M, K, out, lo, up):
        return original(M, K, out, up, lo)
    return wrapped


MUTANTS = [
    ("diagonal kernel stops one diagonal early", "banded_band_sum",
     mutant_short_diagonal),
    ("block window one column too narrow", "banded_blocked",
     mutant_narrow_window),
    ("band measured from the lower side only", "measure_band",
     mutant_lower_band_only),
    ("band promise not checked", "check_band", mutant_no_band_check),
    ("lo/up swapped inside the kernel", "banded_band_sum",
     mutant_swapped_kernel_arguments),
]


# --------------------------------------------------------------------------- #
# Running the real suite sections against a mutant
# --------------------------------------------------------------------------- #


def run_suite():
    """Run the sections that cover every mechanism (fast grids).

    The sections print their own headers; they are swallowed here so the mutant
    table stays readable.
    """
    suite = te.Suite(quiet=True)
    rng = np.random.default_rng(1234)
    bbm.clear_cache()
    with contextlib.redirect_stdout(io.StringIO()):
        te.test_systematic(suite, rng, quick=True)
        te.test_blocks(suite, rng, quick=True)
        te.test_patterns(suite, rng)
        te.test_batches(suite, rng)
        te.test_guards_raises(suite, rng)
        te.test_guards_behaviour(suite, rng)
        te.test_measure_band(suite, rng)
        te.test_fuzz(suite, rng, n_cases=150, max_no=40)
    return suite


def try_mutant(attribute, maker):
    """Install one mutant, run the suite, restore, report the failure count."""
    original = getattr(bbm, attribute)
    setattr(bbm, attribute, maker(original))
    bbm.clear_cache()
    try:
        suite = run_suite()
    finally:
        setattr(bbm, attribute, original)
        bbm.clear_cache()
    return len(suite.failures), suite.checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)

    baseline = run_suite()
    print(f"unmutated implementation: {baseline.checks} checks, "
          f"{len(baseline.failures)} failure(s) (must be 0)\n")

    print(f"{'mutation':<44} {'failures':>9} {'checks':>7}  verdict")
    missed = []
    for name, attribute, maker in MUTANTS:
        failures, checks = try_mutant(attribute, maker)
        verdict = "caught" if failures else "MISSED"
        if not failures:
            missed.append(name)
        print(f"{name:<44} {failures:>9} {checks:>7}  {verdict}")

    print()
    if baseline.failures:
        print(f"FAILED: the unmutated implementation already fails "
              f"{len(baseline.failures)} check(s)")
        return 1
    if missed:
        print("FAILED: the suite missed " + "; ".join(missed))
        return 1
    print("all mutations caught: the suite discriminates")
    return 0


if __name__ == "__main__":
    sys.exit(main())

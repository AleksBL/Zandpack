#!/usr/bin/env python3
"""Run the real ``nozand`` with ``better_banded_matmat`` substituted.

This is a *measurement* harness: the package is not edited.  ``nozand`` does
``from Zandpack.banded_matrix_funcs import bandedmatmat`` at import time, so
patching the module attribute before the script is executed is enough -- every
rank (master SIGMA loop and psi/omega workers) then calls the new function.

Variants (``variant=...`` keyword, stripped before ``nozand`` sees ``argv``):

    variant=orig   no patch at all (the reference run)
    variant=auto   the new function as-is: it measures the band on every call
    variant=bw     the new function told the band once per shape, which is what
                   an integration would do (``nozand`` knows it as ``H0_BW_L``)

Usage, inside a run directory:
    mpirun -np 3 python ../apply_better_banded.py Dir=$PWD variant=bw
"""

from __future__ import annotations

import os
import runpy
import sys

NOZAND = "/home/aleks/Skrivebord/Code/PythonModules/Zandpack/Zandpack/mpi/nozand"
BETTER_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def split_variant(argv):
    """Pull ``variant=...`` out of argv; ``nozand`` gets the rest."""
    keep, variant = [], "orig"
    for arg in argv:
        if arg.startswith("variant="):
            variant = arg.split("=", 1)[1]
        else:
            keep.append(arg)
    return keep, variant


def install(variant):
    """Replace ``Zandpack.banded_matrix_funcs.bandedmatmat`` in place."""
    if variant == "orig":
        return "original"
    sys.path.insert(0, BETTER_DIR)
    import better_banded_matmat as better
    import Zandpack.banded_matrix_funcs as bmf

    if variant == "auto":
        bmf.bandedmatmat = better.bandedmatmat
        return "better (band measured per call)"

    if variant == "bw":
        bands = {}

        def patched(M, K, out, min_nb=5, skip_bw=False, **kwargs):
            key = (M.shape, M.dtype.str)
            band = bands.get(key)
            if band is None:
                band = better.measure_band(M)      # once per shape
                bands[key] = band
            return better.bandedmatmat(M, K, out, min_nb, skip_bw, bw=band,
                                       **kwargs)

        bmf.bandedmatmat = patched
        return "better (band supplied once per shape)"

    raise ValueError(f"unknown variant {variant!r}")


def main():
    args, variant = split_variant(sys.argv[1:])
    description = install(variant)
    from mpi4py import MPI
    if MPI.COMM_WORLD.Get_rank() == 0:
        print(f"[apply_better_banded] bandedmatmat -> {description}")
    sys.argv = ["nozand"] + args
    runpy.run_path(NOZAND, run_name="__main__")


if __name__ == "__main__":
    main()

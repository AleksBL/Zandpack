#!/usr/bin/env python3
"""Launch the real ``nozand`` with an optional cProfile on the master rank.

``nozand`` is a script, not a function: it reads ``sys.argv`` at import time and
branches on its MPI rank.  ``runpy.run_path`` executes it unchanged as
``__main__``, so the profile covers exactly the production code -- this wrapper
neither edits nor re-implements anything in the package.

Only rank 0 (the master, i.e. the SIGMA loop) is profiled:
  * every rank profiling would multiply the distortion,
  * the worker ranks run the psi/omega loop, a different question, and
  * one output file per rank would race on the same filename.

Rank 0 being slower than the workers under the profiler makes the workers wait at
the barriers, which inflates the *communication* phases of the report.  That is
why the phase timings are taken from a clean run and the cProfile run is used
only for the function-level ranking, never for the phase percentages.

Usage (inside the run directory, under mpirun):
    mpirun -np 3 python <this file> Dir=$PWD [prof=/path/prof.out]
Without ``prof=...`` it simply runs ``nozand`` with no profiler at all.
"""

import os
import runpy
import sys

NOZAND = "/home/aleks/Skrivebord/Code/PythonModules/Zandpack/Zandpack/mpi/nozand"


def _split_profile_arg(argv):
    """Pull ``prof=<file>`` out of argv; nozand gets the remaining keywords."""
    keep, prof = [], None
    for arg in argv:
        if arg.startswith("prof="):
            prof = arg.split("=", 1)[1]
        else:
            keep.append(arg)
    return keep, prof


def main():
    from mpi4py import MPI

    rank = MPI.COMM_WORLD.Get_rank()
    args, prof = _split_profile_arg(sys.argv[1:])
    sys.argv = ["nozand"] + args

    if prof and rank == 0:
        import cProfile
        # A full deterministic profile of the master, sorted output written by
        # report.py.  dump_stats() happens inside cProfile.run().
        cProfile.run("runpy.run_path(NOZAND, run_name='__main__')", prof)
    else:
        runpy.run_path(NOZAND, run_name="__main__")


if __name__ == "__main__":
    main()

"""Run parameters for the SIGMA-loop profiling runs.

A copy of ``testing/Croy2009/Initial.py`` with three deliberate changes, all of
which are about measuring rather than physics:

  * ``print_timings = True``  -- this is what makes ``nozand``'s ``TimeBot``
    record and write the per-phase timings of both the master (SIGMA) and the
    worker (psi/omega) loops into ``<name>_save/<name>.MASTER`` / ``.WORKER``.
  * ``saveevery`` is huge      -- no I/O inside the measured window; the loop
    then contains only computation and MPI traffic.
  * name / window / stepsize come from the environment, so one file serves every
    system size and window length of the sweep.

Note ``checkpoints = []`` for the same reason: a checkpoint write in the middle
of the window would show up as a spike in the "Full Save" phase.
"""

import os

import numpy as np
from Zandpack.td_constants import hbar
from Zandpack.Loader import load_dictionary

name = os.environ.get("ZP_NAME", "TDT_Chain")
eps = float(os.environ.get("ZP_EPS", 1e-10))
t0 = float(os.environ.get("ZP_T0", 0.0))
t1 = float(os.environ.get("ZP_T1", 1.0))
stepsize = float(os.environ.get("ZP_STEPSIZE", 0.1))

usesave = False
print_timings = True

LoadFromFull = False
saveevery = int(os.environ.get("ZP_SAVEEVERY", 10 ** 9))   # no mid-run I/O by default
checkpoints = []             # no checkpoint writes
save_checkpoints = False
n_dm_compress = 2
save_PI = False
steps_for_bondcurrent = 10

Adir = name + "/Arrays/"
Arrs = load_dictionary(Adir)

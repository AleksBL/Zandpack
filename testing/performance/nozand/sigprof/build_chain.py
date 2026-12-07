#!/usr/bin/env python3
"""Build the input arrays that ``nozand`` needs, for a scalable 1D chain.

This is a trimmed, parameterised copy of ``testing/Croy2009/croy2009.py``: the
same device/lead construction, the same fitting and input writing, but

  * the number of device sites is set from the environment (``ZP_TX``), so the
    profile can be repeated at the system sizes that matter, and
  * the ``AdaptiveRK4`` / ``shortlib`` reference propagations are dropped.  They
    only produce comparison data; they are irrelevant for profiling ``nozand``
    and would multiply the wall time of this setup step.

The Croy2009 geometry with ``ZP_TX=2`` is reproduced exactly, which is the
sanity check that this copy has not altered the physics of the test.

Written for ``ZP_NAME`` (default ``TDT_Chain``) into ``<cwd>/<ZP_NAME>/Arrays``.
Nothing outside this folder is touched: run it with cwd inside ``sigprof``.
"""

import os
import sys

ZP_TX = int(os.environ.get("ZP_TX", 2))
ZP_NAME = os.environ.get("ZP_NAME", "TDT_Chain")

import numpy as np
import sisl
from Zandpack.TimedependentTransport import TD_Transport

tx = ZP_TX
t_elec = 20
lat_const = 2.5

# ---------------------------------------------------------------- contour ----
lineWB = np.linspace(0.0, 0.0, 1) + 1j * 1e-2
lineNL = np.linspace(-15, 15, 400) + 1j * 1e-2
line = np.vstack((lineWB, lineWB))

# ------------------------------------------------------- device / leads ----
geom_dev = sisl.geom.sc(lat_const, "H").tile(tx + 2, 0)
geom_ep = sisl.geom.sc(lat_const, "H").tile(1, 0).move(
    np.array([lat_const * (tx + 1), 0, 0]))
geom_em = sisl.geom.sc(lat_const, "H").tile(1, 0)

geom_dev = geom_dev.add_vacuum(10, 1).add_vacuum(10, 2).add_vacuum(10, 0)
geom_em = geom_em.add_vacuum(10, 1).add_vacuum(10, 2)
geom_ep = geom_ep.add_vacuum(10, 1).add_vacuum(10, 2)

Test = TD_Transport([geom_em, geom_ep], geom_dev, kT_i=[0.1, 0.1],
                    mu_i=[0.0, 0.0])
Test.Make_Contour(line, 15, pole_mode="JieHu2011")
Test.Electrodes(semi_infs=["-a1", "+a1"])
Test.make_device(elec_inds=[[0], [tx + 1]], Print=False)

elec = sisl.Hamiltonian(
    sisl.geom.sc(lat_const, sisl.Atom(1, R=3.0)).add_vacuum(10, 1).add_vacuum(10, 2))
elec.construct([[0.1, lat_const * 1.1], [0, t_elec]])
Test.run_electrodes(manual_H=[elec, elec])

dev_H = sisl.Hamiltonian(
    sisl.geom.sc(lat_const, sisl.Atom(1, R=3.0)).tile(tx + 2, 0)
    .add_vacuum(10, 1).add_vacuum(10, 2).add_vacuum(10, 0))
dev_H.construct([[0.1, lat_const * 1.1], [0, 1]])
dev_H[0, 1] = 5 ** 0.5
dev_H[1, 0] = 5 ** 0.5
dev_H[tx + 1, tx] = 5 ** 0.5
dev_H[tx, tx + 1] = 5 ** 0.5
Test.run_device(manual_H=dev_H)
Test.read_data()

# ------------------------------------------------------------------- fit ----
NL = 1
min_tol = -0.0 * np.ones(NL)
Test.Fit(fact=1.0, Fallback_W=.5, NumL=NL,
         fit_mode="all",
         force_PSD=True,
         force_PSD_tol=[min_tol.copy(), min_tol.copy()],
         use_analytical_jac=True,
         min_method="SLSQP",
         ebounds=(-5, 5),
         wbounds=(0.01, 0.8),
         gbounds=(None, None),
         tol=-1,
         options={"disp": False, "maxiter": 0, "gtol": 1e-10,
                  "ftol": 1e-10, "iprint": 0},
         fit_real_part=False,
         specific_bounds=None,
         alpha_PO=0.01,
         )

Test.diagonalise()
Test.get_propagation_quantities()
Test.get_dense_matrices(1e-8)
Test.Check_input_to_ODE(loose_fermi=True)
Test.tofile(name=ZP_NAME, tol=1e-8)

print(f"[build_chain] wrote {ZP_NAME}/Arrays  (device sites {tx + 2}, "
      f"python {sys.version_info.major}.{sys.version_info.minor})")

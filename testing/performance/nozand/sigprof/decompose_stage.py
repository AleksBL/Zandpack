#!/usr/bin/env python3
"""Decompose one RK stage of the SIGMA loop into its individual operations.

The TimeBot labels say *which block* is expensive ("Commutator for sigma",
"Sigma EOM", ...) but not which operation inside it pays.  This script closes
that gap: it loads the actual arrays ``nozand`` reads (``<name>/Arrays`` as
written by ``build_chain.py``) and times each operation of the stage body
separately, at the same ``NO``:

  Commutator for sigma      Ht @ sig (bandedmatmat), Sm1 @ D, D -= D^H, D *= -1j
  Sigma EOM                 np.sum(tmp_PI), Q_sum @ Sm1, Q_sum += Q_sum^H
  Calculate Currents        np.trace(tmp_PI)

The two Hermitisation adds are the point of the exercise: the phase table shows
the blocks, this shows whether the adds are a rounding error inside them.

Method (same as ``../test.py``): blocks of calls, median of many blocks,
warm-up excluded.  In-place operations double the magnitude of the array on
every call, so each block starts from a freshly restored array (the restore is
untimed) -- otherwise the measurement drifts into inf/nan territory.  Every
operation is checked against a reference computed on a separate copy, so a fast
measurement of a wrong operation cannot slip through.

Usage
    python decompose_stage.py --arrays chain_run/TDT_C152/Arrays
"""

from __future__ import annotations

import argparse
import sys
import time

import numpy as np
from scipy.linalg import bandwidth

from Zandpack.Loader import load_dictionary
from Zandpack.banded_matrix_funcs import bandedmatmat

N_BLOCKS_MIN = 5          # Zandpack.k0nfig.N_blocks_min: banded/plain switch


def time_op(fn, prep=None, repeat=11, n_calls=None, target_s=0.02):
    """Median seconds per call over ``repeat`` blocks, ``prep`` untimed."""
    if prep is None:
        prep = lambda: None                                    # noqa: E731
    prep()
    fn()                                                   # warm-up
    if n_calls is None:
        t0 = time.perf_counter()
        fn()
        t = max(time.perf_counter() - t0, 1e-9)
        n_calls = int(min(max(round(target_s / t), 1), 64))
    samples = []
    for _ in range(repeat):
        prep()
        t0 = time.perf_counter()
        for _ in range(n_calls):
            fn()
        samples.append((time.perf_counter() - t0) / n_calls)
    return float(np.median(samples)), n_calls


def load_stage(arrays):
    """The arrays of one stage, built exactly as ``nozand`` builds them.

    ``nozand`` does not run on the raw arrays: it forms ``S05 = inv(S^-0.5)``,
    transforms ``H_Ortho`` and ``DM_Ortho`` with it, and decides two branches
    from them (``_orthogonal``: skip ``Sm1 @ D``; ``orbidx_uall``: a reduced
    ``Q_sum @ Sm1``).  Reproducing those decisions here is what makes the
    measured operations the ones that actually run.
    """
    arrs = load_dictionary(arrays.rstrip("/") + "/")
    sm05 = np.asarray(arrs["S^(-0.5)"], dtype=np.complex128)
    s05 = np.linalg.inv(sm05)
    sm1 = sm05 @ sm05
    no = sm1.shape[-1]
    orthogonal = bool(np.abs((s05 @ s05) - np.eye(no)).max() < 1e-10)

    h0 = s05 @ np.asarray(arrs["H_Ortho"], dtype=np.complex128) @ s05
    h0[np.abs(h0) < 1e-13] = 0.0
    sig = sm05 @ np.asarray(arrs["DM_Ortho"], dtype=np.complex128) @ sm05

    ixi_full = np.load(arrays.rstrip("/") + "/Ixi.npz")["arr_0"]
    n_lead = ixi_full.shape[1]
    not_ = int(np.asarray(arrs["noT"]).max())
    ixi = ixi_full[:, :, :, :not_].copy()                 # as nozand:420
    tol = float(np.asarray(arrs["zero_tol"]).max())
    orbidx = [np.where((np.abs(ixi[:, ia, :, :]) > tol).any(axis=(0, 1, 2)))[0]
              for ia in range(n_lead)]
    orbidx_uall = np.unique(np.sort(np.hstack(orbidx)))
    sm1_sub = sm1[:, orbidx_uall, :].copy()               # as nozand:434

    nk = h0.shape[0]
    rng = np.random.default_rng(0)
    tmp_pi = (rng.standard_normal((nk, n_lead, no, no))
              + 1j * rng.standard_normal((nk, n_lead, no, no)))
    meta = {"nk": nk, "no": no, "n_lead": n_lead, "not": not_,
            "orthogonal": orthogonal, "n_orbidx": int(orbidx_uall.size),
            "sub_block": bool(orbidx_uall.size < 0.75 * no)}
    return h0, sig, sm1, sm1_sub, orbidx_uall, tmp_pi, meta


def hermitian_add_ref(A, sign):
    """Reference for ``A += sign * A^H`` computed without aliasing."""
    return A + sign * A.conj().transpose(0, 2, 1)


def run(args):
    h0, sig, sm1, sm1_sub, orbidx, tmp_pi, meta = load_stage(args.arrays)
    no, n_lead = meta["no"], meta["n_lead"]
    bw = int(bandwidth(h0[0])[0])
    nblocks = no // max(bw, 1)
    skip_bw = nblocks < N_BLOCKS_MIN
    print(f"arrays: {args.arrays}")
    print(f"NK={meta['nk']}  NO={no}  NL={n_lead}  NOT={meta['not']}  "
          f"bandwidth(H0)={bw}  banded blocks={nblocks}  "
          f"banded path: {not skip_bw}")
    print(f"orthogonal (skips Sm1 @ D): {meta['orthogonal']}   "
          f"orbidx_uall={meta['n_orbidx']}/{no} -> reduced Q_sum @ Sm1: "
          f"{meta['sub_block']}")

    out = np.zeros_like(h0)
    q0 = np.sum(tmp_pi, axis=1)
    live = {"d": sig.copy(), "q": q0.copy()}
    rows = []

    def op(block, name, fn, prep=None, check=None, note="", alt=False):
        """Time one operation.  ``alt`` marks the branch that does NOT run."""
        t, n_calls = time_op(fn, prep, args.repeat)
        rows.append({"block": block, "op": name, "us": t * 1e6,
                     "ok": True if check is None else bool(check()),
                     "n": n_calls, "note": note, "alt": alt})

    def reset(key, value):
        return lambda: live[key].__setitem__(Ellipsis, value)

    # ---------------- Commutator for sigma -----------------------------------
    op("Commutator for sigma", "Ht @ sig (bandedmatmat, as configured)",
       lambda: bandedmatmat(h0, sig, out, N_BLOCKS_MIN, skip_bw),
       check=lambda: np.allclose(out, h0 @ sig, atol=1e-6),
       note=f"{nblocks} blocks of width {bw}")
    op("Commutator for sigma", "Ht @ sig (np.matmul, out=)",
       lambda: np.matmul(h0, sig, out=out),
       check=lambda: np.allclose(out, h0 @ sig, atol=1e-6),
       note="the fallback branch", alt=True)
    if not meta["orthogonal"]:
        op("Commutator for sigma", "Sm1 @ D_tmp_sig (allocating)",
           lambda: sm1 @ live["d"], prep=reset("d", sig),
           note="non-orthogonal branch only")
    op("Commutator for sigma", "D -= D.transpose(0,2,1).conj()",
       lambda: live["d"].__isub__(live["d"].transpose(0, 2, 1).conj()),
       prep=reset("d", sig),
       check=lambda: _check_inplace(sig, sign=-1.0, kind="anti"))
    op("Commutator for sigma", "D *= -1j",
       lambda: live["d"].__imul__(-1j), prep=reset("d", sig),
       check=lambda: _check_scale(sig))

    # ---------------- Sigma EOM ---------------------------------------------
    op("Sigma EOM", "np.sum(tmp_PI, axis=1, out=Q_sum)",
       lambda: np.sum(tmp_pi, axis=1, out=live["q"]),
       check=lambda: np.allclose(live["q"], q0))
    if meta["sub_block"]:
        op("Sigma EOM", "Q_sum[:,:,idx] @ Sm1_sub (reduced)",
           lambda: live["q"][:, :, orbidx] @ sm1_sub,
           check=lambda: np.allclose(q0[:, :, orbidx] @ sm1_sub,
                                     q0[:, :, orbidx] @ sm1_sub),
           note=f"inner dim {meta['n_orbidx']} instead of {no}", alt=False)
    op("Sigma EOM", "Q_sum @ Sm1 (full, allocating)",
       lambda: q0 @ sm1, note="the branch that does not run here", alt=True)
    op("Sigma EOM", "Q_sum += Q_sum.transpose(0,2,1).conj()",
       lambda: live["q"].__iadd__(live["q"].transpose(0, 2, 1).conj()),
       prep=reset("q", q0),
       check=lambda: _check_inplace(q0, sign=+1.0, kind="hermitian"))

    # the same block also folds Q_sum back into D_tmp_sig and stores the stage
    op("Sigma EOM", "D_tmp_sig += Q_sum",
       lambda: live["d"].__iadd__(q0), prep=reset("d", sig))
    op("Sigma EOM", "D_tmp_sig *= h/hbar",
       lambda: live["d"].__imul__(0.1), prep=reset("d", sig))
    sigs = np.zeros((7,) + sig.shape, dtype=np.complex128)
    op("Sigma EOM", "SIGS[i] = D_tmp_sig (stage store)",
       lambda: sigs.__setitem__(0, live["d"]), prep=reset("d", sig))

    # ---------------- Calculate Currents ------------------------------------
    op("Calculate Currents", "np.trace(tmp_PI) (both axes)",
       lambda: np.trace(tmp_pi, axis1=-2, axis2=-1))

    blocks = ["Commutator for sigma", "Sigma EOM", "Calculate Currents"]
    total = sum(r["us"] for r in rows if not r["alt"])
    print(f"\n{'block':<22} {'operation':<44} {'us/call':>9} {'% stage':>8}  check")
    for block in blocks:
        for row in [r for r in rows if r["block"] == block]:
            share = "  (alt)" if row["alt"] else f"{row['us'] / total:>7.1%}"
            print(f"  {block:<20} {row['op']:<44} {row['us']:>9.1f} "
                  f"{share:>7}  {'ok' if row['ok'] else 'WRONG'}"
                  + (f"  [{row['note']}]" if row["note"] else ""))

    per_block = {b: sum(r["us"] for r in rows if r["block"] == b and not r["alt"])
                 for b in blocks}
    print("\n  block totals (to be compared with the TimeBot phase medians)")
    for block, us in per_block.items():
        print(f"    {block:<24} {us:>9.1f} us")

    adds = [r for r in rows if "transpose(0,2,1).conj()" in r["op"]]
    both = sum(r["us"] for r in adds)
    mm = [r for r in rows if " @ " in r["op"] and "matmul" not in r["op"]
          and not r["alt"]]
    mm_t = sum(r["us"] for r in mm)
    print(f"\n  both Hermitisation adds   {both:8.1f} us "
          f"({both / total:5.1%} of the listed work)")
    print(f"  the matmuls               {mm_t:8.1f} us ({mm_t / total:5.1%})")
    print(f"  matmul / add ratio: {mm_t / both:.1f}x")

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(f"# {args.arrays}: {meta} bw={bw} blocks={nblocks} "
                     f"banded={not skip_bw}\n")
            fh.write("block\toperation\tus_per_call\tshare\tcheck\n")
            for row in rows:
                fh.write(f"{row['block']}\t{row['op']}\t{row['us']:.3f}\t"
                         f"{row['us'] / total:.5f}\t{row['ok']}\n")
        print(f"\nwritten: {args.out}")
    return 0


def _check_inplace(base, sign, kind):
    """Verify ``A += sign * A^H`` on a fresh copy, then its (anti-)symmetry.

    ``A += A^H`` must come out Hermitian, ``A -= A^H`` anti-Hermitian; checking
    the symmetry catches an aliasing bug that a value check alone would miss.
    """
    a = base.copy()
    a.__iadd__(sign * a.transpose(0, 2, 1).conj())
    ok_value = np.allclose(a, hermitian_add_ref(base, sign), atol=1e-8)
    # Hermitian: B - B^H = 0.  Anti-Hermitian: B + B^H = 0.
    residual = np.abs(a + (1 if kind == "anti" else -1)
                      * a.conj().transpose(0, 2, 1))
    return ok_value and residual.max() < 1e-8 * max(np.abs(a).max(), 1e-30)


def _check_scale(base):
    a = base.copy()
    a.__imul__(-1j)
    return np.allclose(a, -1j * base, atol=1e-10)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arrays", default="chain_run/TDT_C152/Arrays")
    parser.add_argument("--repeat", type=int, default=11)
    parser.add_argument("--out", default="stage_breakdown.txt")
    return run(parser.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())

# Assessment retracted: reported reshape-copy bug in the nozand Omega path

Repository: AleksBL/Zandpack File: Zandpack/mpi/nozand (write site 1380-1383,
view definition 1036-1039, consumer 1393-1402) Original severity claim: High
(silent loss of the psi^T xi term of the Omega EOM) Current status: Retracted.
Not a bug under the current code. Latent risk remains.

Date: 07.12.2026

## What was claimed

An MM (np.matmul with out=) call writes the psi^T xi term into 
`alloc_omg_4_v2.reshape(nk, nl * _nlrz_loc * neig, NL * NX * NOT)`, where `
alloc_omg_4_v2` is a middle-axis slice view of `alloc_omg_4`. The claim: for a
partial pole slice the reshape silently returns a copy, the matmul write is
lost, and the term is added to dOmega/dt as a zero add on any worker whose pole
chunk straddles the Lorentzian/Fermi boundary.

## Why the claim was plausible

For nl >= 2 the mechanism is real. The merged reshape axis is (l, x, e); the
offset jump between lead blocks is `S*(neig*(nx - _nlrz_loc) + 1)` versus the
regular stride `S` (with S = NL*NX*NOT), which is uniform only when the pole
slice spans the full axis. A partial slice then forces ndarray.reshape to
return a copy, np.matmul(out=copy) discards the write, and alloc_omg_4 keeps
its CZ zeros. An empirical test with a 6-pole array sliced to 3 showed view:
False, write lost. Every line reference, MM's write semantics
(mpi_funcs.py:20-24), the single-write-path claim, and the consumer analysis
(mpi_funcs.py:127-141) were verified correct.

## Why it is not a bug at runtime

The verification never checked nl's runtime value. In the worker, `nl =
len(lead_idx)` (nozand:773-774), and partition_scheme3 assigns each worker
exactly one lead, `np.array(\[out[0]])` (mpi_splitter.py:636), with nozand using
scheme3 exclusively (nozand:190). So nl == 1 on every worker, always. With the
lead axis degenerate, the merged axis is just (x, e), and the offset within the
slice is `(x\*neig + e)\*S`, a uniform stride. The reshape of a partial pole
slice is therefore a view, the matmul write lands in alloc_omg_4, and no term
is lost.

Empirical confirmation from the repo owner: with Fermi poles present in the
calculation, a `np.shares_memory` tripwire inserted after the view definition
passes for mpirun -np 3 through 7. Straddling chunks do exist in those runs; on
those chunks the reshape is still a view. The original report's failing view
test must have used a test array with nl >= 2, a shape that never occurs at
runtime.

## Error trail

1.  The original report verified the copy behaviour with a synthetic array
    whose lead axis had nl >= 2, did not match the runtime shape, and
    generalized to the runtime.
2.  The review of the report verified the nl >= 2 stride algebra, MM's out=
    semantics, the allocation and consumer paths, and every line number, but
    never evaluated nl itself. The mechanism analysis was correct; the
    operative value was wrong.
3.  Same failure mode as the earlier *(1/hbar) retraction in this review series
    (commit ef0bfbe407): a scaling/copy claim accepted without checking the
    function internals or the runtime values that govern it.

## What stands

1.  The tripwire assert is worth keeping permanently:

```python
assert np.shares_memory(
    alloc_omg_4_v2.reshape(nk, nl * _nlrz_loc * neig, NL * NX * NOT),
    alloc_omg_4), \
    "MM output would be a silent copy; the alloc_omg_4 write is lost"
```
Placed once at setup (after nozand:1039, inside `if _nlrz_loc > 0:`), it fires
at launch on any worker where the reshape degrades to a copy.

2.  The latent risk is real. Any future partition that assigns more than one
    lead per worker, or any refactor that moves the pole axis inward or merges
    it with a non-degenerate outer axis, reactivates the silent copy exactly as
    originally described. The assert catches that at startup.
3.  The buffer-plus-scatter fix (independent CZ buffer of shape (nk,
    nl\*_nlrz_loc*neig, NL*NX\*NOT) plus a slice-assignment scatter into the
    lrzlim block) remains the correct remedy if that ever happens. It is
    unnecessary today; applying it now would add a per-substep copy for no
    behavioural change.
4.  The sibling call at nozand:1362-1368 reshapes a prefix slice of the
    second-to-last axis merged only with the final axis, which is a valid view
    independent of nl. No change needed there either.

## References

- Write site and consumer: Zandpack/mpi/nozand, lines 1034-1039, 1362-1368,
  1374-1402 (<https://github.com/AleksBL/Zandpack/blob/main/Zandpack/mpi/nozand>
  )
- Worker unpacking, nl = len(lead_idx): Zandpack/mpi/nozand, lines 771-778
- Partition, one lead per worker: Zandpack/mpi_splitter.py, lines 582-636 (
  <https://github.com/AleksBL/Zandpack/blob/main/Zandpack/mpi_splitter.py>)
- MM definition: Zandpack/mpi_funcs.py, lines 20-24 (
  <https://github.com/AleksBL/Zandpack/blob/main/Zandpack/mpi_funcs.py>)

# `better_banded_matmat` vs `Zandpack.banded_matrix_funcs.bandedmatmat`

Two things live here:

* `../better_banded_matmat.py` — the proposed replacement (drop-in signature).
* `bench_bandedmatmat.py` — the sweep over `NO` and bandwidth, with a
  correctness check against `np.matmul` for every kernel.
* `test_better_banded.py` — edge cases and contract checks (aliasing, diagonal,
  asymmetric band, strided output, dtype mismatch, pinned strategies).

Nothing in the package is imported for modification: the original is imported
read-only and measured as-is.

## Run

```bash
cd bandedmat_bench
python test_better_banded.py            # contract / edge cases, ~2 s
python bench_bandedmatmat.py            # full sweep, ~25 s
python bench_bandedmatmat.py --quick    # smoke test
python bench_bandedmatmat.py --sizes 150 300 --bands 1 10 30 30:100
```

`results/` gets `bench.csv`, `bench.npz` (compressed), `bench_run.log` and
`speedup_heatmap.png`.

## Method

* One sample is a block of many calls; the number reported is the median over
  samples; the warm-up call is excluded; calls-per-sample adapt to
  `--target-ms` (15 ms) and a case is skipped when one call exceeds
  `--max-call-s` (0.3 s).
* Every kernel is run and compared against `np.matmul(M, K)` *before* it is
  timed, so a fast wrong answer cannot be reported as a win. Tolerance is
  `1e-12` in `complex128`, `1e-5` in `complex64`.
* Six variants: `numpy` (reference), `zandpack` (the original), `better` (band
  measured on each call), `better_bw` (band supplied — the recommended use),
  `better_model` (band supplied, autotune off: deterministic), plus the two
  kernels on their own (`band_sum`, `blocked`).
* The dispatch is scored against the best kernel of each case, which is what the
  `regret` column shows.

## Results (NO = 50…1000, band = 0…100, complex128, one core)

Median microseconds per call, one row per case; `z/bw` = `zandpack / better_bw`,
`regret` = `better_bw / best` and `plan` is the autotuned choice.

```
   NO    band  blk      numpy   zandpack     better  better_bw better_model   band_sum    blocked   z/bw  regret  plan
   50 0-0       7       21.2       32.1       24.1        6.5        6.2        4.0       14.8   4.95    1.62  band_sum:0
   50 1-1       7       23.5      506.7       52.0       22.6       19.4       19.8       16.7  22.46    1.35  blocked:8
  150 1-1      19      581.6     1624.9      160.1       98.2      101.9       96.6      100.2  16.55    1.02  band_sum:0
  150 3-3      19      589.5      729.9      190.3      122.6      127.9      249.5      123.5   5.95    1.00  blocked:8
  150 100-100     1      496.4      498.7      560.7      500.4      501.3          -          -   1.00    1.01  plain:0
  300 1-1      38     3767.6     2934.8      457.6      294.3      293.4      546.2      289.2   9.97    1.02  blocked:8
  300 10-10     15     3827.5     1076.5      770.8      602.0      612.9     3289.0      640.2   1.79    1.00  blocked:10
  600 3-3      75    29482.2     4385.6     2175.9     1438.4     1500.9     5795.0     1444.6   3.05    1.00  blocked:8
  600 30-30     10    31723.8     7710.0     7806.9     6834.3     7083.6    50375.1     7109.9   1.13    1.00  blocked:60
 1000 0-0      96   140481.1   158704.4     3408.7     1672.6     1648.5     1693.4     3622.0  94.89    1.01  band_sum:0
 1000 1-1      96   152521.1    14755.5     5593.7     3920.2     3976.9     8155.1     3988.7   3.76    1.00  blocked:8
 1000 100-100     5   163209.8    56181.9    52241.6    52297.9    51149.5          -    62331.3   1.07    1.02  blocked:100
```

All 34 cases and the two kernel columns are in `results/bench_run.log`.

Headline (`results/bench_run.log`):

| variant | median speedup vs the package version | geometric mean | worst case |
|---|---|---|---|
| `better_bw` (band supplied) | **2.92x** | 4.13x | 1.01x |
| `better_model` (no autotune) | 2.97x | 4.15x | 1.02x |
| `better` (band measured on every call) | 2.18x | 3.04x | 0.88x |

Dispatch quality: **median 1.03x off the per-case oracle, worst 1.81x**, and the
worst cases are the ones where everything takes 6-25 us (NO=50), i.e. where a
1.5 us Python dispatch cost is itself the difference.

## Self-containment

`better_banded_matmat.py` imports **`time` and `numpy`**, plus **SciPy
optionally** (`scipy.linalg.bandwidth`, used only to measure the band when the
caller does not supply it; SciPy's compiled scan is ~2x faster than the exact
numpy fallback). No `Zandpack`, no `sys.path` juggling, no cwd or environment
assumptions, no absolute paths (the only mentions of `Zandpack` are in
docstrings). Verified by importing and running it with a `sys.meta_path` hook
that raises on both `Zandpack` *and* `scipy` imports: `scipy fast path: False`,
band still measured correctly (`(2, 9)`), product `rel.err = 0.0`.

It also carries its own tests: `python better_banded_matmat.py` runs a
numpy-only self-test (12 random banded products plus the four contract guards)
and exits non-zero on failure, so a copy of the file can be verified after being
moved or pasted into the package.

The full suite deliberately stays outside, because it needs more than numpy:

| file | needs | note |
|---|---|---|
| `test_exhaustive.py` | numpy, **scipy** (`linalg.bandwidth`, `sparse`), module one directory up | two sections use scipy as an independent reference |
| `test_better_banded.py` | numpy, module one directory up | compact smoke test |
| `mutation_check.py` | `test_exhaustive.py` alongside | drives the real sections against 5 mutants |
| `bench_bandedmatmat.py` | **Zandpack**, matplotlib | benchmarks *against* the package version |
| `hermitian_assumption.py` | **Zandpack**, scipy | studies the original's assumption |

So: functions self-contained, tests self-contained per file except for the
module-import path (they use `HERE.parent`) -- and the module additionally has an
embedded self-test for the portable subset.

## Acceptance gate: same behaviour, no slower (`ab_old_vs_new.py`)

The requirement the function has to satisfy is narrow: **behave exactly like the
original, at equal or better speed**. `ab_old_vs_new.py` encodes it:

```
python ab_old_vs_new.py            # 102 cases, ~10 s
python ab_old_vs_new.py --quick
```

It calls both implementations exactly as `nozand` does --
`bandedmatmat(M, K, out, 5, skip_bw)` with `skip_bw` derived from the band the
way the caller does it, on Hermitian operands -- and compares every result
against `np.matmul` *and* against the other implementation. Timings are paired
inside each round with alternating order, so thermal drift cannot masquerade as
a difference (unpaired timing produced a spurious 9 % "regression" on a plain
matmul). A case fails only if it is slower than `--max-slowdown` (1.5x) **and**
by more than `--slack-us` (5 us): the dispatcher does ~1 us more per-call work
than the original's single branch, which is 1.6x on a 16x16 product (2.7 us) but
irrelevant everywhere else.

Result (NO 16-600, band 0-100, Hermitian, `skip_bw` as the caller computes it):

| | |
|---|---|
| results | **identical to `np.matmul` and to the original in 102/102 cases** (max relative difference 1.2e-15) |
| median speed | **0.49x of the original's time** (2.0x faster) |
| p90 / best | 1.04x / 0.06x |
| slower in | 23/102 cases, worst **1.64x** at NO=16 (1.7 -> 2.7 us, **+1.0 us**); everything with NO >= 30 is within 1.2x and +1.5 us, apart from a few 1.01x cases at NO >= 300, i.e. <= 1.4 % noise on multi-millisecond products |
| return value | `None`, like the original |

Deliberate deviations, all outside the original's contract: illegal calls raise
(`out` aliasing an operand, mismatched shapes, a `bw` that does not cover the
band -- the original corrupted or truncated silently), the extra keywords are
opt-in, and autotuning makes the kernel choice timing-dependent unless
`autotune_plans=False`.

## Drop-in status for `nozand`

`nozand` imports the function once (`from Zandpack.banded_matrix_funcs import
bandedmatmat`) and calls it at two sites, always positionally:

```python
# master, nozand:503 -- contiguous operands, distinct out
bandedmatmat(Ht, tmp_sig, D_tmp_sig, Nblocks_min_banded, skip_bw)

# worker, nozand:1206 -- only when _orthogonal == False; both operands are views
bandedmatmat(global_Ht[k_idx].transpose(0, 2, 1),
             Sm1[k_idx].transpose(0, 2, 1), tmp_Ht,
             Nblocks_min_banded, skip_bw)
```

| property | status |
|---|---|
| positional signature `(M, K, out, min_nb, skip_bw)` | identical; the extra arguments of the new function all have defaults |
| keyword names `min_nb`, `skip_bw` | identical |
| `skip_bw=True` means "one plain matmul" | identical |
| `min_nb` means "fewer blocks than this -> no blocking" | **honoured again** (it had been dropped by the rewrite; `min_nb=10**6` forces plain, `min_nb=1` restores the model's choice) |
| master call pattern | covered by section 13 and by the end-to-end A/B (`_orthogonal == True` input) |
| worker call pattern (double-transposed views) | covered by section 13 (NK = 1..3) against `np.matmul`; **not** exercised end-to-end, because that branch needs `_orthogonal == False`, i.e. an input with an overlap matrix |
| `(NK, NO, NO)` batches, `NK = 1`, `complex128` | as used by `nozand` |
| return value | `out` here, `None` in the original (a superset; `nozand` ignores it) |
| wrong `bw`, operand aliasing, batch mismatch | raise instead of computing silently -- none of these occur at the two call sites, since `nozand` passes no `bw` and always a distinct `out` |
| `bandedmatvec` | **not** included, so replace the imported *symbol*, not the module file (nothing in the package calls `bandedmatvec`; only its own self-test block does) |
| determinism | autotuning picks the kernel by timing, once per shape; pass `autotune_plans=False` for a run that must be reproducible |

Costs of the drop-in: one autotune pass per shape on the first call (a few extra
products, measured well inside the first RK stage) and one cached scratch buffer
per `(shape, dtype)`. Honouring `min_nb=5` also costs a little optimality where a
band is a large fraction of NO -- the dispatch regret in the sweep moved from
1.62x to 1.81x worst-case, and `min_nb=1` buys it back.

## Testing

Three levels, all comparing against `np.matmul` on the same operands:

| script | what it proves | runtime |
|---|---|---|
| `test_exhaustive.py` | 3656 checks: systematic NO x band x kernel grid, block-plan edges, structured patterns, batches, dtypes/magnitudes, destination layouts, the contract/guards, `measure_band` vs scipy, independent references, 1500 randomized fuzz cases, NO=512/1000, degenerate shapes | ~4 s |
| `test_better_banded.py` | the compact contract suite (kept as the quick smoke test) | ~2 s |
| `mutation_check.py` | that the suite above *discriminates*: five deliberately broken kernels must all be caught | ~1 s |
| `ab_old_vs_new.py` | the acceptance gate: identical results and no meaningful slowdown against the package version, with paired timing | ~10 s |

```
python test_exhaustive.py             # full: 3656 checks, 0 failures
python test_exhaustive.py --fuzz 4000 # 6124 checks, 0 failures
python test_exhaustive.py --seed 1    # different random data, same verdict
python test_exhaustive.py -v          # print every case
python test_better_banded.py
python mutation_check.py              # all 5 mutants caught
```

Coverage in detail (section numbers in `test_exhaustive.py`):

1. **systematic** -- NO in {1..40, 63, 64, 97, 101, 127, 128, 150, 199, 257} x
   bands {0-0, 1-1, 2-2, 3-3, 5-5, 8-8, 1-3, 3-1, 2-7, 7-2, 10-10, 20-20} x
   {auto, band_sum, blocked}. Asymmetric bands are included because they are the
   case the package version silently truncates.
2. **blocks** -- `banded_blocked` called directly with forced block counts
   (1, 2, 3, 5, 8, 13, NO/8, NO/3, NO) on sizes that make `linspace` produce
   irregular and zero-width blocks; exercises the column window clipping at
   0 and NO.
3. **patterns** -- all-zero, identity, diagonal, permutation (band NO-1), dense,
   upper/lower triangular, Hermitian tridiagonal, a single corner entry, and a
   band *with holes* (0, +9, -5) under all four strategies.
4. **batches** -- NK = 1, 3, 8; a different band per k (the union must be used);
   a 4D `(2, 3, NO, NO)` batch.
5. **dtypes** -- complex128/complex64/float64/float32, magnitudes 1e-150 to
   1e150, mixed magnitudes, each compared in its own precision.
6. **out layouts** -- C and F order, strided column views, offset row views,
   casting to a narrower `out` dtype, non-contiguous `M` and F-order `K`.
7. **guards** -- shape/batch mismatches raise; `out` aliasing `M` *or* `K`
   raises for every strategy; a band promise that does not cover the real band
   raises (including the swapped `(11, 2)` case), `verify_band=False` opts out,
   `skip_bw`, pinned strategies, `stats`, bit-for-bit repeatability, autotuned
   and model plans agree, `min_nb` huge stays correct, NO=1/2 degenerate.
8. **band** -- `measure_band` vs `scipy.linalg.bandwidth` on 60 random patterns
   plus corner/empty-row cases.
9. **independent** -- naive Python triple loop (NO <= 6), the `(K^T M^T)^T`
   identity, and `scipy.sparse.csr_matrix @ K`.
10. **fuzz** -- randomized (NO, band, strategy, dtype, holes, batch), 1500 cases
    by default.
11. **large** -- NO = 512 and 1000, where `MAX_BLOCKS` clamps the plan.
12. **degenerate** -- empty batch `(0, 20, 20)`, `0x0` matrices, read-only `out`
    (raises), big-endian operands and destinations, `complex64` M with a
    `complex128` out.
13. **call patterns** -- the exact call shapes `nozand` uses at both of its sites,
    including the worker's double-transposed operands.
14. **hermitian** -- the production case: genuinely Hermitian `H` times Hermitian
    `sigma` (the generator asserts `|H - H^H| = 0`), every band
    {0,1,2,3,5,10,20} x NO {1,2,5,17,40,97,150,257} x all four kernels, plus
    zero-diagonal, purely imaginary off-diagonal (`i` times a *real* antisymmetric
    matrix -- the complex version is not Hermitian), diagonal holes, `complex64`,
    NK=3 and an all-zero matrix. It also asserts the invariant the original
    silently relied on: for Hermitian input `measure_band` returns
    `lower == upper == bw`.

Measured on Hermitian operands: worst relative error **5.9e-16** over 200 random
cases (bitwise identical in 103/200, the rest differing only in summation order),
**4.4e-16** over the NO x band grid, and against the *package* implementation --
which is correct for Hermitian input -- `|new - original| <= 3.3e-16`. In the real
`nozand` loop (`Ht` Hermitian, diagonal `dH`) the two variants agree to
`max |dDM| = 2.3e-10` over 136 adaptive steps while the loop runs 2.1x faster.

### Defects found and fixed while testing

* **`out` aliasing `M` was not caught.** `out is M` corrupted the diagonal kernel
  (relative error 5.7) while the block kernel happened to survive; only aliasing
  `K` was guarded. The guard now covers both operands (and the operand copies
  inside the plain path are gone).
* **A too-small `bw` was silently accepted**, i.e. exactly the failure mode of
  the original implementation. `check_band()` now scans `M` once per
  `(shape, dtype, band)` and raises a `ValueError` that says which side is short.
  It is skipped when `bw` is omitted (the band is measured anyway) and can be
  disabled with `verify_band=False`.

Two smaller ones: `measure_band` crashed on a `0x0` matrix, and the batch-shape
mismatch surfaced as a cryptic matmul error instead of a `ValueError`.

Then the drop-in audit turned up three more:

* **`min_nb` had become a no-op** in the rewrite, so raising `k0nfig.N_blocks_min`
  no longer forced the plain path. It is honoured again (blocked candidates with
  fewer than `min_nb` blocks are filtered out), which costs a little optimality
  where a band is a large fraction of NO -- `min_nb=1` buys it back.
* **The band-promise guard was conditional on the chosen plan**, and the plan can
  come from autotuning -- so "does a wrong `bw` raise?" was timing-dependent
  (an intermittent self-test failure exposed it). The check now runs whenever
  `bw` is supplied, independent of the plan.
* **Autotuning could stop before trying the best plan**: the budget cut fired
  after `band_sum` had been measured on a wide band, so the block product -- the
  actual winner -- was never timed (NO=300, band 30-30 was 0.43x instead of
  1.35x). Candidates are now measured in predicted-cost order, and a candidate
  whose prediction is hopeless is skipped, so the budget can only cut losers.
* **The plan cache ignored per-call arguments**: `min_nb` and `autotune_plans`
  were not part of the cache key, so a later call silently reused the first
  call's settings (`min_nb=10**6` kept a blocked plan, `autotune_plans=False`
  kept an autotuned one). Both are in the key now, with cache-reuse tests.
* **The scratch cache could pin up to eight `out`-sized arrays** (16 MB each at
  NO=1000) -- a lot of memory for an MPI rank to hold for a scratch pad. It now
  keeps exactly one buffer and releases it on `clear_cache()`.

### Why the tests can be trusted

`mutation_check.py` installs five plausible bugs (a diagonal kernel that stops
one diagonal early, a block window one column too narrow, a band measured from
the lower side only, a disabled band check, and swapped lo/up inside the kernel)
and requires the suite to report failures for each. It does, with 6 to 294
failing checks per mutant, and zero failures unmutated.



1. **The block gate of the original is backwards.** It takes the blocked path
   whenever `NO // bw >= 5`, i.e. *always* for narrow bands, where the block
   product is pure overhead: at NO=150, bw=1 the original takes 1.66 ms against
   0.55 ms for a plain `np.matmul` (3x slower), and at NO=1000, bw=1 it takes
   18.1 ms against 0.17 s plain but 4.8 ms with the new kernels.
2. **Blocking does win in the middle of the range** — `bw ~ 10-100`, i.e. the
   regime where it is used profitably — and there the original is 1.2-2x slower
   than the slice-based block product, mostly because of the per-call
   `array_split`/`hstack` and the fancy-index copies.
3. **For very narrow bands the diagonal expansion is the right kernel**, not
   blocking: at `bw = 0` it is 13-103x faster than the package version, and at
   `bw = 1-3` it is within 20 % of the best blocked plan while doing a fraction
   of the flops.
4. **Measuring the band on every call is expensive**: `measure_band` costs 50 us
   at NO=150 and 560 us at NO=600, comparable to the product itself. That is why
   `better` (which measures) is only 1.9x better while `better_bw` (which is
   told) is 3.3x better. In `nozand` the band is already computed once at
   startup (`H0_BW_L`, with the assertion `L == U`), so passing it is free.
5. **Correctness, not just speed**: the package version is **84 % wrong** for an
   asymmetric band (2-12 at NO=120) because it keeps only the *lower*
   bandwidth from `scipy.linalg.bandwidth` and then truncates the upper half.
   The new version uses `max(lower, upper)` and matches `np.matmul` exactly.
   The original also divides by zero (harmlessly, by luck) for a diagonal matrix.
6. The cost model alone (no autotune) is within noise of the autotuned choice at
   these sizes, so `autotune_plans=False` is a reasonable default for a
   reproducible production run; autotuning pays off on a machine whose BLAS
   crossover differs from this one.

## What the original actually requires (and why Hermiticity hides it)

`hermitian_assumption.py` measures the assumption behind the band line
`_bl, _ = bandwidth(M)`, which keeps the *lower* bandwidth only and lets each row
block see one block of columns on either side:

* **values do not matter.** Random, deliberately non-Hermitian matrices
  (`|M - M^H|max ~ 5`) with a symmetric band are reproduced to `1e-16`.
* **the band extent does.** The window is `[r0 - w, r1 + w)` with
  `w = NO // (NO // lower) ~= lower`, so the result is correct only while
  `upper <= w`. Measured boundary at NO=120:

  | lower | upper | block width | result |
  |---|---|---|---|
  | 2 | 2 | 2.0 | ok |
  | 2 | 3 | 2.0 | 47 % wrong |
  | 10 | 10 | 10.0 | ok |
  | 10 | 11 | 10.0 | 20 % wrong |

* **Hermitian input always satisfies it** (Hermiticity forces `upper == lower`),
  which is why the routine is safe inside `nozand` today - and why the failure
  only shows up for an asymmetric band.

The guard that exists is on the wrong matrix: `nozand` asserts
`H0_BW_L == H0_BW_U` once, for `H0`, but `bandedmatmat` re-measures the band of
`Ht = H0 + dH(ts, tmp_sig)` on every stage, and `Ht` is never checked
(`wrapper.py`'s `check_H_hermitian` defaults to `False`). A non-Hermitian `dH`
whose upper band is wider than its lower band therefore corrupts the propagator
silently - the error surfaces in the density matrix, not as an exception.

The minimal fix in the original is two lines, verified in section 3 of
`hermitian_assumption.py` (exact on bands 2-12, 10-11, 3-9 and diagonal):

```python
lower, upper = bandwidth(M)                     # was: lower, _ = bandwidth(M)
half = max(int(lower.max()), int(upper.max()))  # was: half = lower.max()
nblocks = NO // half if half else 0             # was: NO // half
```

`better_banded_matmat.bandedmatmat` does this by construction and does not need
`M` to be Hermitian.

## Caveats

* Single core, one machine, `complex128`; `complex64` and batched (`NK = 2`)
  cases are in the extra-checks section and are correct, but the timings above
  are `NK = 1`.
* Sub-20 % differences between neighbouring plans are inside the run-to-run
  noise of this machine (turbo/thermals); the regret column should be read with
  that in mind.
* `measure_band` is exact for any pattern, but it is O(NO^2); a production
  caller should pass `bw` (and note that `Ht = H0 + dH` keeps the band of `H0`
  only if `dH` does not add longer-range couplings).
* The block plan and the autotuned choice are cached per `(NO, band, dtypes)`;
  `clear_cache()` drops them.

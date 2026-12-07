#!/usr/bin/env bash
# Build, run and report the SIGMA-loop profile for one device size.
#
#   ./run_profile.sh 150            # 150 device orbitals -> NO=150
#   ./run_profile.sh 40 0.5         # NO=42, 0.5 time units
#   ./run_profile.sh 150 2.0 --prof  # also cProfile the master rank
#
# Everything is written inside this folder: the input arrays and the save
# directory under chain_run/, the collected timings under runs/.
set -euo pipefail

SITES=${1:-150}
T1=${2:-2.0}
shift $(( $# >= 2 ? 2 : $# )) || true
WANT_PROF="no"
for arg in "$@"; do [ "$arg" = "--prof" ] && WANT_PROF="yes"; done

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NAME="TDT_C$(printf '%s' "$SITES")"

export ZANDPACK_HBAR=1.0 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLBACKEND=Agg RK_method=RK45 SISL_NUM_PROCS=1

mkdir -p "$HERE/runs"
cd "$HERE/chain_run"

# 1. input arrays for this device size (device sites = SITES, NO <= SITES)
if [ ! -d "$NAME/Arrays" ]; then
    echo "== building $NAME (this takes ~15 s up to NO~150)"
    ZP_TX=$(( SITES - 2 )) ZP_NAME="$NAME" python ../build_chain.py > "build_$NAME.log" 2>&1
    tail -1 "build_$NAME.log"
fi

# 2. the measured run: print_timings is on in this Initial.py
rm -rf "$NAME"_save
echo "== clean run: $NAME, t1=$T1, 3 MPI ranks"
ZP_NAME="$NAME" ZP_T1="$T1" mpirun -np 3 nozand Dir="$PWD" 2>&1 | tail -2
rm -rf "$HERE/runs/$NAME"_save && mv "$NAME"_save "$HERE/runs/"

# 3. optional cProfile of the master rank (function-level ranking only)
if [ "$WANT_PROF" = "yes" ]; then
    rm -rf "$NAME"_save
    echo "== cProfile run of the master rank"
    ZP_NAME="$NAME" ZP_T1="${T1}" mpirun -np 3 python ../prof_nozand.py \
        Dir="$PWD" prof="$HERE/runs/${NAME,,}_prof.out" 2>&1 | tail -2
    rm -rf "$NAME"_save
fi

# 4. report
cd "$HERE"
PROF_ARG=""
[ "$WANT_PROF" = "yes" ] && PROF_ARG="--prof runs/${NAME,,}_prof.out"
python report.py --roots runs --figure "sigma_profile.png" $PROF_ARG \
    > "sigma_profile_report.txt" 2>&1
tail -3 sigma_profile_report.txt
echo "== done: sigma_profile.png, sigma_profile_report.txt"

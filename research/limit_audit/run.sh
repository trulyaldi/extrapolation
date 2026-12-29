#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
export PYTHONPATH="$PWD/src" EXTRAPLUS_CACHE=off OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
here=research/limit_audit
out="${1:-$here/output}"
mkdir -p "$out"
python "$here/benchmark.py" "$out/baseline.csv" --baseline
python "$here/benchmark.py" "$out/new.csv"
python "$here/extra.py" "$out/extra.csv"
python "$here/profile.py" "$out/profile.csv"
python "$here/benchmark.py" "$out/checkbase.csv" --baseline --check
python "$here/benchmark.py" "$out/checknew.csv" --check
python "$here/summarize.py" "$out"
python "$here/stress.py" "$out/stress.csv"
python "$here/forecast.py" "$out/forecast.csv"

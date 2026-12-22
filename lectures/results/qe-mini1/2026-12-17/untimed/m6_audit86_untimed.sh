#!/bin/bash
# QuantEcon/benchmarks#86 on qe-mini1's CPU, untimed, so outside a quiet window: every lecture-jax
# lecture with its figures saved, in float64 and in float32 (FIGURES=1), then float64 with float32's
# sample (SAME_SAMPLE=1) for the 16 lectures that call jax.random. JAX 0.12.1 in ~/bench/audit-86,
# lecture-jax at e28bac4, the runner from ~/bench/benchmarks's checkout. Caps per lecture are in
# caps-m6.txt: float64 lectures max(300 s, 3x October's slower M6 time); float32 lectures
# max(300 s, 5x October's M6 time). Output in a .noindex folder (QuantEcon/benchmarks#59).
# Run as: caffeinate -i -s bash m6_audit86_untimed.sh
set -u
A=~/bench/audit-86; B=~/bench/benchmarks
R=$A/run-$(date -u +%F)-m6-untimed.noindex
mkdir -p $R
cp "$0" caps-m6.txt random-lectures.txt $R/ 2>/dev/null
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-m6.txt
cd $A
{ echo "== start $(date -u +%FT%TZ)"; echo "benchmarks $(git -C $B rev-parse HEAD)"; echo "lecture-jax $(git -C $A/lecture-jax rev-parse HEAD)"
  sw_vers | tr '\n' ' '; echo; .venv/bin/python -c "import jax; print('jax', jax.__version__)"; uptime; } > $R/run-info.txt
uv pip freeze --python .venv/bin/python > $R/environment.txt
FIGURES=1 DTYPES="float64 float32" LIST=lectures.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu > $R/figures.log 2>&1
SAME_SAMPLE=1 DTYPES=float64 LIST=$R/random-lectures.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu > $R/same-sample.log 2>&1
echo "== end $(date -u +%FT%TZ)" >> $R/run-info.txt

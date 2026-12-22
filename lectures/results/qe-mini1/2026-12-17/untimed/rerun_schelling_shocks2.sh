#!/bin/bash
# schelling_shocks in float64 hit its 440 s cap (5x October's float32 M6 time) in the untimed pass's
# figures rerun and same-sample run, where float32 took 93 s. Rerun both with its cap raised to
# 2220 s (caps-m6.txt), to measure it before tonight's timed passes.
set -u
A=~/bench/audit-86; B=~/bench/benchmarks; R=$A/run-2026-12-17-m6-untimed.noindex
cd $A; cp rerun_schelling_shocks2.sh $R/
. ./watchdog.sh; watchdog $R 8 & WD=$!; trap 'kill $WD 2>/dev/null' EXIT
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-m6.txt
FIGURES=1 DTYPES=float64 LIST=$R/schelling-shocks.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu >> $R/figures.log 2>&1
SAME_SAMPLE=1 DTYPES=float64 LIST=$R/schelling-shocks.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu >> $R/same-sample.log 2>&1
echo "== schelling_shocks float64 reruns at 2220 s end $(date -u +%FT%TZ)" >> $R/run-info.txt

#!/bin/bash
# Reruns schelling_shocks's float64 figures run in the untimed pass. At 07:18:37 UTC on 2026-12-17
# a test of watchdog.sh, with a 1 GB cap and matching every run_lecture.py, stopped the real run at
# 1,487 MB. watchdog.sh now matches only runs writing under ~/bench/audit-86.
set -u
A=~/bench/audit-86; B=~/bench/benchmarks; R=$A/run-2026-12-17-m6-untimed.noindex
cd $A; cp rerun_schelling_shocks.sh watchdog.sh $R/
. ./watchdog.sh; watchdog $R 8 & WD=$!; trap 'kill $WD 2>/dev/null' EXIT
echo schelling_shocks > $R/schelling-shocks.txt
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-m6.txt
FIGURES=1 DTYPES=float64 LIST=$R/schelling-shocks.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu >> $R/figures.log 2>&1
echo "== schelling_shocks float64 figures rerun end $(date -u +%FT%TZ)" >> $R/run-info.txt

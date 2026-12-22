#!/bin/bash
# Resumes m6_audit86_untimed.sh's pass in its own run folder, after Claude Code stopped it at about
# 06:58 UTC on 2026-12-17, when qe-mini1 was short of memory (during overborrowing's float64 run):
# the 8 lectures whose figures it hadn't saved (untimed-remaining.txt), then the same-sample runs.
# watchdog.sh stops any lecture over CAPGB of memory and records every lecture's peak in memory.txt.
# Run detached, from ~/bench/audit-86: nohup caffeinate -i -s bash m6_audit86_untimed_resume.sh &
set -u
CAPGB=${CAPGB:-8}
A=~/bench/audit-86; B=~/bench/benchmarks
R=$A/run-2026-12-17-m6-untimed.noindex
cd $A
cp m6_audit86_untimed_resume.sh untimed-remaining.txt watchdog.sh $R/
. ./watchdog.sh
watchdog $R $CAPGB & WD=$!
trap 'kill $WD 2>/dev/null' EXIT
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-m6.txt
echo "== resume $(date -u +%FT%TZ), memory cap ${CAPGB} GB a lecture" >> $R/run-info.txt
rm -rf $R/whole/overborrowing      # its stopped run left an empty .err and figures folder
FIGURES=1 DTYPES="float64 float32" LIST=$R/untimed-remaining.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu >> $R/figures.log 2>&1
SAME_SAMPLE=1 DTYPES=float64 LIST=$R/random-lectures.txt bash $B/lectures/whole/lectures_set.sh $R/whole 1 cpu > $R/same-sample.log 2>&1
echo "== end $(date -u +%FT%TZ)" >> $R/run-info.txt

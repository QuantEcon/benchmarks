#!/bin/bash
# QuantEcon/benchmarks#86 on qe-mini1's CPU, timed: every lecture-jax lecture three times in float64
# and in float32, in a quiet window agreed with every session there, with the sessions left running
# (Matt, 2026-11-01). JAX 0.12.1 in ~/bench/audit-86, lecture-jax at e28bac4, the runner from
# ~/bench/benchmarks's checkout. Caps per lecture are in caps-m6.txt, as in m6_audit86_untimed.sh,
# and the whole set has TOTAL seconds (5.5 h; Matt, "Three passes, longer window (Recommended)", by
# 08:57 UTC on 2026-12-17, after the untimed pass showed a pass takes 75-95 min): perl's alarm ends the
# set, and a lecture already running then ends by its own cap, so the worst case is TOTAL plus the
# largest cap, 37 min, plus overborrowing's two figures runs at their caps, 74 min: 7 h 21 min.
# As m6_p2_run.sh: only the console's animated wallpaper and macOS's Photos analysis are paused,
# and only while busy; cputimes.txt has every process's CPU time at the start and the end, and
# samples.txt the busiest processes each minute. watchdog.sh stops any lecture over CAPGB of memory
# and records every lecture's peak, and the machine's free memory each minute, in memory.txt (after
# Claude Code stopped the untimed pass on 12-17 when the Mac ran short); memcaps-m6.txt gives
# overborrowing 20 GB, which passed 8 GB in 2 s in both precisions. After the timed set, overborrowing's
# untimed figures runs, which the 8 GB cap stopped in the untimed pass. Output in a .noindex folder.
# Run detached, from ~/bench/audit-86: nohup caffeinate -i -s bash m6_audit86_timed.sh > timed.out 2>&1 &
set -u
TOTAL=19800
CAPGB=${CAPGB:-8}
A=~/bench/audit-86; B=~/bench/benchmarks
R=$A/run-$(date -u +%F)-m6-timed.noindex
mkdir -p $R
cp "$0" caps-m6.txt memcaps-m6.txt watchdog.sh $R/ 2>/dev/null
. ./watchdog.sh
state() {
  echo "== $1: $(date '+%F %T %Z') ($(date -u +%T) UTC)"; uptime
  ps -Ao pid,stat,pcpu,comm -r | head -10
  pmset -g therm | grep -v '^Note'; pmset -g | grep lowpowermode; pmset -g batt | head -1
}
cputimes() { echo "== $1: $(date -u +%FT%TZ)"; ps -Ao pid,ppid,time,comm; }
sample() { while sleep 60; do { echo "== $(date -u +%T)"; uptime; ps -Ao pid,pcpu,comm -r | sed -n 2,7p; } >> $R/samples.txt; done; }
busy() { for p in "$@"; do ps -o pcpu= -p $p | awk -v p=$p '$1 > 1 {print p}'; done; }
PAUSED=$(busy $(pgrep -f '^/System/Library/ExtensionKit/Extensions/WallpaperAerialsExtension'))
[ -n "$PAUSED" ] && PAUSED="$PAUSED $(busy $(pgrep -f '^/System/Library/Frameworks/VideoToolbox.framework/.*/VTDecoderXPCService'))"
PAUSED=$(echo $PAUSED)
photos() {
  local p; p=$(busy $(pgrep -f '^/System/Library/PrivateFrameworks/(Media|Photo)Analysis.framework/.*/(mediaanalysisd|photoanalysisd)$'))
  p=$(echo $p)
  [ -z "$p" ] && return
  kill -STOP $p; PAUSED=$(echo $PAUSED $p)
  echo "== pausing Photos analysis: $p at $(date -u +%T)" >> $R/state.txt
}
finish() {
  kill $SAMPLER $WD 2>/dev/null
  if [ -n "$PAUSED" ]; then kill -CONT $PAUSED; echo "== resumed: $PAUSED at $(date '+%T')" >> $R/state.txt; fi
  cputimes end >> $R/cputimes.txt
  state after >> $R/state.txt
  echo "== exit $(date -u +%FT%TZ)" >> $R/state.txt
}
SAMPLER=""; WD=""
trap finish EXIT
state before > $R/state.txt
cputimes start > $R/cputimes.txt
if [ -n "$PAUSED" ]; then echo "== pausing the wallpaper: $PAUSED" >> $R/state.txt; kill -STOP $PAUSED
else echo "== the wallpaper is not playing" >> $R/state.txt; fi
photos
[ -n "$PAUSED" ] && { sleep 30; state paused >> $R/state.txt; }
sample & SAMPLER=$!
watchdog $R $CAPGB $R/memcaps-m6.txt & WD=$!
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-m6.txt
cd $A
{ echo "benchmarks $(git -C $B rev-parse HEAD)"; echo "lecture-jax $(git -C $A/lecture-jax rev-parse HEAD)"
  sw_vers | tr '\n' ' '; echo; .venv/bin/python -c "import jax; print('jax', jax.__version__)"; } > $R/run-info.txt
uv pip freeze --python .venv/bin/python > $R/environment.txt
echo "== set start $(date -u +%FT%TZ)" >> $R/state.txt
DTYPES="float64 float32" LIST=lectures.txt perl -e 'alarm shift; exec @ARGV' $TOTAL \
  bash $B/lectures/whole/lectures_set.sh $R/whole 3 cpu > $R/lectures-set.log 2>&1
rc=$?
echo "== set end $(date -u +%FT%TZ), exit $rc" >> $R/state.txt
U=$A/run-2026-12-17-m6-untimed.noindex
echo overborrowing > $R/overborrowing.txt
FIGURES=1 DTYPES="float64 float32" LIST=$R/overborrowing.txt CAPS=$R/caps-m6.txt \
  bash $B/lectures/whole/lectures_set.sh $U/whole 1 cpu >> $U/figures.log 2>&1
echo "== overborrowing figures end $(date -u +%FT%TZ)" >> $R/state.txt

#!/bin/bash
# QuantEcon/benchmarks#86 on qe-wharton1-gpu's TITAN RTX at 0b:00.0, under both card locks, which the
# caller takes and this releases on exit: every lecture-jax lecture wholly in float64 and in float32.
#  1. Timed: PASSES passes (3, as on the M6), all within TOTAL_T seconds.
#  2. Untimed, if UNTIMED=1: every lecture with its figures saved in both precisions (FIGURES=1), then
#     float64 on float32's sample (SAME_SAMPLE=1) for the 16 lectures that call jax.random, all within
#     TOTAL_U seconds.
# JAX 0.12.1 in ~/bench/audit-86 (titan_setup.sh), lecture-jax at e28bac4, the runner from
# ~/bench/benchmarks at e47cd58. Each lecture has its cap from caps-titan.txt (caps_titan.py). perl's
# alarm ends a phase at its TOTAL, and a lecture already running then ends by its own cap, which the
# script waits for before going on or releasing the locks, so a phase's worst case is its TOTAL plus
# the largest cap (aiyagari_jax, 3,450 s). state.txt samples the machine every ten minutes. JAX's
# defaults otherwise, as October's card runs.
# Launch: ssh qe-wharton1-gpu 'mkdir ~/.lock-gpu-0b && { mkdir ~/.lock-gpu-43 || { rmdir ~/.lock-gpu-0b; false; }; } \
#   && { nohup setsid bash ~/bench/audit-86/titan_audit86.sh > ~/bench/audit-86/titan.out 2>&1 < /dev/null & }'
set -u
L0=~/.lock-gpu-0b; L1=~/.lock-gpu-43
[ -d "$L0" ] && [ -d "$L1" ] || { echo "both card locks must be held; not starting"; exit 1; }
PASSES=${PASSES:-3}; TOTAL_T=${TOTAL_T:-18000}; UNTIMED=${UNTIMED:-1}; TOTAL_U=${TOTAL_U:-9000}
A=~/bench/audit-86; B=~/bench/benchmarks
R=$A/run-$(date -u +%F)-titan
mkdir -p $R
cd $A
cp "$0" caps-titan.txt lectures.txt random-lectures.txt $R/
state() {
  echo "== $1: $(date "+%F %T %Z") ($(date -u +%T) UTC)"; uptime
  nvidia-smi --query-gpu=index,pci.bus_id,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used,clocks_throttle_reasons.active --format=csv,noheader
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader
  free -g | head -2
  ps -eo pid,user,stat,pcpu,rss,comm --sort=-pcpu | head -8
}
sample() { while sleep 600; do state sample >> $R/state.txt; done; }
# a lecture the alarm left running, still under its own cap: wait for it, so no two share the card
settle() { while pgrep -u "$USER" -f lectures/run_lecture.py > /dev/null; do sleep 10; done; }
finish() {
  settle
  kill $SAMPLER 2>/dev/null
  state after >> $R/state.txt
  rmdir "$L1" "$L0"; echo "== locks released $(date -u +%FT%TZ)" >> $R/state.txt
}
SAMPLER=""
trap finish EXIT
state before > $R/state.txt
sample & SAMPLER=$!
export ROOT=$A PY=.venv/bin/python RUNNER=$B/lectures/run_lecture.py ENV_INFO=$B/precision CAPS=$R/caps-titan.txt
{ echo "benchmarks $(git -C $B rev-parse HEAD)"; echo "lecture-jax $(git -C $A/lecture-jax rev-parse HEAD)"
  uname -a; nvidia-smi --query-gpu=index,pci.bus_id,name,driver_version,vbios_version --format=csv,noheader
  .venv/bin/python -c "import jax; print('jax', jax.__version__)"
  JAX_PLATFORMS=cuda CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 .venv/bin/python -c \
    "import jax, jax.numpy as jnp; d = jax.devices(); print(d, d[0].device_kind); print(float(jnp.ones((256, 256)).sum()))"
} > $R/run-info.txt 2>&1 || { echo "== the card check failed $(date -u +%FT%TZ)" >> $R/state.txt; exit 1; }
cp environment.txt $R/environment.txt
budget() { perl -e 'alarm shift; exec @ARGV' "$@"; }

echo "== timed start $(date -u +%FT%TZ): $PASSES passes within $TOTAL_T s" >> $R/state.txt
DTYPES="float64 float32" LIST=lectures.txt budget $TOTAL_T \
  bash $B/lectures/whole/lectures_set.sh $R/whole $PASSES cuda > $R/lectures-set.log 2>&1
rc=$?; settle
echo "== timed end $(date -u +%FT%TZ), exit $rc" >> $R/state.txt

if [ "$UNTIMED" = 1 ]; then
  U=$R/untimed; mkdir -p $U
  echo "== untimed start $(date -u +%FT%TZ): within $TOTAL_U s" >> $R/state.txt
  t0=$(date +%s)
  FIGURES=1 DTYPES="float64 float32" LIST=lectures.txt budget $TOTAL_U \
    bash $B/lectures/whole/lectures_set.sh $U/whole 1 cuda > $U/figures.log 2>&1
  rc=$?; settle
  echo "== figures end $(date -u +%FT%TZ), exit $rc" >> $R/state.txt
  left=$(( TOTAL_U - ($(date +%s) - t0) ))
  if [ $left -gt 0 ]; then
    SAME_SAMPLE=1 DTYPES=float64 LIST=random-lectures.txt budget $left \
      bash $B/lectures/whole/lectures_set.sh $U/whole 1 cuda > $U/same-sample.log 2>&1
    rc=$?; settle
    echo "== same-sample end $(date -u +%FT%TZ), exit $rc" >> $R/state.txt
  else echo "== no time left for the same-sample runs" >> $R/state.txt; fi
fi
echo ALLDONE >> $R/state.txt

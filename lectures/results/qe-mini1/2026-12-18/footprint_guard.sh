# QuantEcon/benchmarks#86: the RSS watchdog misses a lecture whose memory is compressed or swapped
# (overborrowing float64 reached a 45 GB footprint at 1.5 GB RSS on 2026-12-18). Every 3 s, read each
# audit lecture process's footprint and stop one over its cap (memcaps file, else the default) with SIGTERM.
# The RSS watchdog still enforces each cap on resident memory; this guard is for memory it can't see, so
# its default is 12 GB (kesten_processes_jax runs at about 8 GB resident in both precisions).
# footprint_guard.sh <run dir> [<memcaps file>] [<default GB>]
R=$1; caps=${2:-/dev/null}; default=${3:-12}
while true; do
  for pid in $(pgrep -f "run_lecture.py .*--out $HOME/bench/audit-86/"); do
    lec=$(ps -o command= -p $pid | sed -n 's|.*lectures/\([A-Za-z0-9_]*\)\.md.*|\1|p'); [ -z "$lec" ] && continue
    line=$(footprint -p $pid 2>/dev/null | grep -m1 'Footprint:') || continue
    mb=$(echo "$line" | awk '{for (i=1;i<=NF;i++) if ($i=="Footprint:") {v=$(i+1); u=$(i+2)}} END {m=(u=="GB")?1024:(u=="MB")?1:(u=="KB")?1/1024:0; printf "%d", v*m}')
    gb=$(awk -v l="$lec" '$1 == l {print $2; exit}' "$caps"); cap=$(( ${gb:-$default} * 1024 ))
    if [ "${mb:-0}" -gt "$cap" ]; then
      kill -TERM $pid; echo "$(date -u +%T) pid $pid ($lec) STOPPED by footprint_guard at a ${mb} MB footprint, over the $((cap / 1024)) GB cap" >> $R/memory.txt
    fi
  done
  sleep 3
done

# Sourced by the #86 launchers. watchdog <run dir> <cap in GB> [<memcaps file>]: every 2 s, records each
# lecture process's peak resident memory in memory.txt and stops one that passes its cap with SIGTERM,
# logging it, so a lecture can't press the shared machine (16 sessions) for memory. The memcaps file's
# `<lecture> <GB>` lines set a lecture's own cap: overborrowing's is 20 GB (Matt, 2026-12-17, "Higher
# cap, in the window"). One line a minute in memory.txt gives the machine's free memory and swap. Each
# run's start and end lines carry vm_stat's Swapouts count, so a run during which the Mac swapped can be
# marked (server-maintenance's suggestion, 2026-12-17).
swapouts() { vm_stat | awk '/Swapouts/ {gsub(/\./, "", $2); print $2}'; }
watchdog() {
  local R=$1 default=$2 caps=${3:-/dev/null} n=0
  while sleep 2; do
    for pid in $(pgrep -f "run_lecture.py .*--out $HOME/bench/audit-86/" 2>/dev/null); do   # ours only
      rss=$(ps -o rss= -p $pid 2>/dev/null | tr -d ' '); [ -z "$rss" ] && continue
      lec=$(ps -o command= -p $pid | grep -oE 'lectures/[a-z0-9_]+\.md' | head -1 | sed 's|lectures/||; s|\.md||')
      gb=$(awk -v l="$lec" '$1 == l {print $2; exit}' "$caps"); capkb=$(( ${gb:-$default} * 1024 * 1024 ))
      f=$R/.peak-$pid; old=$(cat $f 2>/dev/null || echo 0)
      if [ "$rss" -gt "$old" ]; then echo $rss > $f
        [ "$old" = 0 ] && echo "$(date -u +%T) pid $pid: $(ps -o command= -p $pid | grep -oE 'lectures/[a-z0-9_]+\.md --dtype [a-z0-9-]+( --[a-z-]+)*' ), swapouts $(swapouts)" >> $R/memory.txt
      fi
      if [ "$rss" -gt "$capkb" ]; then
        kill -TERM $pid; echo "$(date -u +%T) pid $pid STOPPED at $((rss / 1024)) MB, over the $(( capkb / 1048576 )) GB cap" >> $R/memory.txt
      fi
    done
    for f in $R/.peak-*; do [ -e "$f" ] || continue; pid=${f##*-}
      if ! kill -0 $pid 2>/dev/null; then echo "$(date -u +%T) pid $pid ended, peak $(( $(cat $f) / 1024 )) MB, swapouts $(swapouts)" >> $R/memory.txt; rm -f $f; fi
    done
    n=$((n + 1)); [ $((n % 30)) = 0 ] && echo "$(date -u +%T) machine: $(memory_pressure 2>/dev/null | tail -1); swapouts $(swapouts); $(sysctl -n vm.swapusage)" >> $R/memory.txt
  done
}

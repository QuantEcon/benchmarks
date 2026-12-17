#!/bin/bash
# QuantEcon/benchmarks#4: every lecture in lectures.txt as used (as written, JAX's defaults), timed per cell.
#   ./lectures_set.sh <out dir> <repetitions> <platform>...      platforms: cuda (card 0b:00.0) or cpu
# Each lecture has CAP seconds, an hour by default; perl's alarm stands in for timeout, which macOS lacks.
# CAPS names a file of `<lecture> <seconds>` lines, a cap for each lecture it lists; CAP covers the rest.
# DTYPES runs each lecture at each precision in turn, on each platform: `as-written` by default,
# or for example "float64 float32" (run_lecture.py's --dtype). LIST names the lectures.
# ROOT holds lectures.txt and lectures/<lecture>.md; PY has the lectures' imports; ENV_INFO is
# benchmarks' precision/. The defaults are the machines' layout; the workflow sets its own.
# For #86: FIGURES=1 saves each run's figures (run_lecture.py's --figures) under <lecture>/figures/,
# and SAME_SAMPLE=1 draws float64's samples as float32 does (--same-sample, float64 runs only). Each
# adds a tag to the run's file names, since neither run is for timing.
cd "${ROOT:-$HOME/bench/lectures-all}"
PY=${PY:-.venv/bin/python}; RUNNER=${RUNNER:-run_lecture.py}; ENV_INFO=${ENV_INFO:-$HOME/bench/benchmarks/precision}
DTYPES=${DTYPES:-as-written}; LIST=${LIST:-lectures.txt}
OUT=$1; REPS=$2; shift 2
mkdir -p "$OUT"
cap() { perl -e 'alarm shift; exec @ARGV' "$@"; }
if [ -n "$CAPS" ] && { [ ! -f "$CAPS" ] || [ ! -r "$CAPS" ]; }; then echo "CAPS: can't read $CAPS from $PWD" >&2; exit 1; fi
for rep in $(seq 1 "$REPS"); do
  for lec in $(cat "$LIST"); do
    lcap=$(awk -v l="$lec" '$1 == l {print $2; exit}' "${CAPS:-/dev/null}"); lcap=${lcap:-${CAP:-3600}}
    for plat in "$@"; do
      mkdir -p "$OUT/$lec"
      if [ "$plat" = cuda ]; then dev="JAX_PLATFORMS=cuda CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0"; else dev="JAX_PLATFORMS=cpu"; fi
      for dt in $DTYPES; do
        tag=""; extra=()
        [ "$FIGURES" = 1 ] && tag="$tag-figures"
        [ "$SAME_SAMPLE" = 1 ] && [ "$dt" = float64 ] && tag="$tag-same-sample" && extra+=(--same-sample)
        name="$plat-$dt$tag-$rep"
        [ "$FIGURES" = 1 ] && extra+=(--figures "$OUT/$lec/figures/$name")
        if [ "$dt" = as-written ] && [ -z "$tag" ]; then err="$plat-$rep.err"; else err="$name.err"; fi
        cap "$lcap" env $dev MPLBACKEND=Agg "$PY" "$RUNNER" "lectures/$lec.md" --dtype "$dt" \
          --out "$OUT/$lec/$name.json" --env-info "$ENV_INFO" "${extra[@]}" \
          > /dev/null 2> "$OUT/$lec/$err"
        status=$?
        summary=$("$PY" -c "import json,sys; r=json.load(open(sys.argv[1])); print(f\"{r['lecture_s']:.1f} s, cells ok {r['all_ok']}, {r['default_float']}\")" "$OUT/$lec/$name.json" 2>/dev/null || echo "no result")
        echo "$(date +%T) $lec $plat $dt$tag rep $rep: exit $status, $summary"
      done
    done
  done
done
echo ALLDONE

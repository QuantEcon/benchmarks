"""Time caps for QuantEcon/benchmarks#86 on qe-wharton1-gpu's TITAN RTX, from October's card runs
(lectures/results/qe-wharton1-gpu/2026-10-25/whole). The 13 float64 lectures, run on the card in both
precisions in October: max(300 s, 3 x the slower precision's longest run), as caps-m6.txt. The other 16
ran only as written (float32): max(600 s, 20 x the longest run), since the TITAN's float64 rate is 1/32
of its float32 rate and the M6's untimed pass lost schelling_shocks' float64 runs to a 5x cap.
Rounded up to 10 s. usage: caps_titan.py <october whole dir> <lectures.txt> <lectures-float64.txt>"""
import json, math, sys
from pathlib import Path
whole, lst, f64 = Path(sys.argv[1]), sys.argv[2], set(open(sys.argv[3]).read().split())
for lec in open(lst).read().split():
    d = whole / lec
    if lec in f64:
        pats, mult, floor = ["cuda-float32-*.json", "cuda-float64-*.json"], 3, 300
    else:
        pats, mult, floor = ["cuda-as-written-*.json"], 20, 600
    ts = [json.load(open(p))["lecture_s"] for pat in pats for p in d.glob(pat)]
    print(lec, max(floor, math.ceil(mult * max(ts) / 10) * 10))

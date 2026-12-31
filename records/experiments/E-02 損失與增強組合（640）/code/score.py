"""用法: score.py a.csv [b.csv ...]。每個 checkpoint 的總分（% 槳長，越低越好）與彙總。"""
import csv
import sys
from collections import defaultdict

import numpy as np

W = {"T001": .30, "hard": .20, "c03": .125, "b18": .125, "b06": .125, "b10": .125}
for path in sys.argv[1:]:
    C = defaultdict(lambda: defaultdict(list))
    for r in csv.DictReader(open(path)):
        if r["stem"] == "T001_003669":
            continue
        miss = r["miss"] == "1"
        e1, e2 = (100.0, 100.0) if miss else (100 * float(r["e1"]), 100 * float(r["e2"]))
        if r["group"].startswith("train"):
            continue
        C[r["run"], int(r["ep"])][r["group"].split("_")[0]].append((miss, e1, e2))  # hard_B17 等四組合成 hard
    S = {k: sum(w * np.mean([min(100, max(a, b)) for _, a, b in g[n]]) for n, w in W.items()) for k, g in C.items()}
    v = np.array(list(S.values()))
    best = min(S, key=S.get)
    print(f"== {path}: n={len(v)} best/median/worst {v.min():.2f}/{np.median(v):.2f}/{v.max():.2f} best={best}")
    for run in sorted({k[0] for k in S}):
        print(f"   {run}: median {np.median([s for k, s in S.items() if k[0] == run]):.2f}")
    T = [x for g in C.values() for x in g["T001"]]
    A = [x for g in C.values() for n in W for x in g[n]]
    for name, X in (("T001", T), ("all", A)):
        hit = [x for x in X if not x[0]]
        print(f"   {name}: miss {100*np.mean([x[0] for x in X]):.1f}%  p1>10% {100*np.mean([x[1]>10 for x in hit]):.1f}%  "
              f"p2>10% {100*np.mean([x[2]>10 for x in hit]):.1f}%  p1 med {np.median([x[1] for x in hit]):.2f}  p2 med {np.median([x[2] for x in hit]):.2f}")
    print("   per group (median over ckpts):", {n: round(float(np.median([np.mean([min(100, max(a, b)) for _, a, b in g[n]]) for g in C.values()])), 2) for n in W})

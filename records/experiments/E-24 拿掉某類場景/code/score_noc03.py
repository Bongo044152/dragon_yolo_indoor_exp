"""C03 驗證計分：L005 回槳段與各槳長的失敗率，改之前對改之後（同底、同種子）。判準寫死在這裡，跑完不改。
用法: python score_noc03.py   （新成績 L005_cap100x_s2.csv、L005_r2PRc_s4.csv 先放到 report/L005rec/deepx/）"""
import os, sys, warnings
import numpy as np
warnings.simplefilter("ignore"); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../metric")); import l005_full as l
X = {"cap100x", "r2PRc", "eq100chk"}; l.RUNS[:] = [k for k in l.RUNS if k[0] not in X]   # 參考位置不含這次的新模型
C = l.cons(None); L = np.hypot(C[:, 2] - C[:, 0], C[:, 3] - C[:, 1]); r = L / np.nanpercentile(L, 98); B = [(0, .5), (.5, .7), (.7, 9)]
rng = np.random.default_rng(0); idx = np.flatnonzero(l.REC); runs = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
def bad(k): m, a, b, _ = l.ev(l.fam[k], C); return m | a | b, m
R = {}
for k in [("eq100", "2"), ("eq100chk", "2"), ("cap100x", "2"), ("eq100", "3"), ("r2PR", "4"), ("r2PRc", "4"), ("r2GR", "2"), ("r2GP", "5")]:
    if k not in l.fam: print(k, "還沒有"); continue
    x, m = bad(k); R[k] = x[:, l.REC].mean() * 100
    print(f"{k[0]} s{k[1]}｜{len(x)} 份權重｜回槳失敗 {R[k]:.1f}%（各份 {', '.join('%.0f' % (100 * q) for q in x[:, l.REC].mean(1))}）漏抓 {100 * m[:, l.REC].mean():.1f}%｜其餘划槳段 {100 * x[:, ~l.REC].mean():.2f}%｜槳長 <5成 / 5~7成 / 其餘 {[round(100 * float(x[:, (r >= a) & (r < b)].mean()), 1) for a, b in B]}")
for a, b, lo, hi, t in ((("eq100", "2"), ("cap100x", "2"), 15, 30, ("沒有它也行", "少不了 C03")), (("r2PR", "4"), ("r2PRc", "4"), 15, 30, ("光靠 C03 就能救", "救不了"))):
    if a not in R or b not in R: continue
    p, q = bad(a)[0].mean(0), bad(b)[0].mean(0); d = [np.mean(np.concatenate([q[s] - p[s] for s in (runs[i] for i in rng.integers(0, len(runs), len(runs)))])) * 100 for _ in range(4000)]
    print(f"{a[0]} → {b[0]}：{R[a]:.1f}% → {R[b]:.1f}%，差 {R[b] - R[a]:+.1f}（以 {len(runs)} 次回槳重抽，95% 區間 {np.percentile(d, 2.5):+.1f}～{np.percentile(d, 97.5):+.1f}）→ {t[0] if R[b] <= lo else t[1] if R[b] >= hi else '看不出來'}")

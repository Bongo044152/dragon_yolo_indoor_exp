"""L005 回槳失敗率的版本差距：seed 與趟（8 趟）一起重抽。用法: python l005_diff.py 甲-乙 ..."""
import sys, warnings; import numpy as np; warnings.simplefilter("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0]); from l005_full import *
T = [(a, b) for a, b in ((619, 661), (769, 812), (921, 957), (1091, 1110), (1225, 1285), (1372, 1401), (1654, 1686), (1796, 1825))]; rng = np.random.default_rng(0); n = np.array([b - a + 1 for a, b in T])
def tab(v):   # seed × 趟 的失敗幀數
    C = cons(v); o = []
    for k in sorted(RUNS):
        if k[0] == v: m, a, b, _ = ev(fam[k], C); f = (m | a | b).mean(0); o.append([f[(f0 >= x) & (f0 <= y)].sum() for x, y in T])
    return np.array(o)
for q in sys.argv[1:]:
    A, B = (tab(v) for v in q.split("-")); d = []
    for _ in range(10000): t = rng.integers(0, 8, 8); w = n[t].sum(); d.append(100 * (A[rng.integers(0, len(A), len(A))][:, t].sum(1).mean() - B[rng.integers(0, len(B), len(B))][:, t].sum(1).mean()) / w)
    print(f"{q}：{100*A.sum(1).mean()/n.sum():.1f} 對 {100*B.sum(1).mean()/n.sum():.1f}，差 {100*(A.sum(1).mean()-B.sum(1).mean())/n.sum():+.1f} [{np.percentile(d,2.5):+.1f}, {np.percentile(d,97.5):+.1f}]")

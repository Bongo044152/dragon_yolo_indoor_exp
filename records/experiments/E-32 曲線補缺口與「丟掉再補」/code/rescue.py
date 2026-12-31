"""把「飛掉」的幀當成漏抓丟掉，再用曲線補。
判斷：用前後各 3 個抓得到的幀（6 幀內，不含自己）擬合出這一幀該在哪，偏超過 THR 槳長就算飛掉。飛掉的常是連續 1～3 幀，而且會連累隔壁看起來也偏。所以在偏最多的地方附近，找「丟掉後前後就順了」的最短一段；一樣短的丟信心最低的。找不到就只丟偏最多的那幀。
用法: python rescue.py [門檻 %...]   在 L005 人工標註 77 張上比「只補漏抓」和「丟掉再補」，兩邊都不平滑"""
import collections, csv, glob, os, re, sys
import numpy as np
D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D, D + "/../trail"]
from compare import curve
from fill import track


def reject(P, conf, thr=.10, most=.2):
    """回傳丟掉飛掉幀的軌跡與丟掉的幀號。最多丟 most 比例，避免整段亂掉時一直丟。"""
    P = P.copy(); ok = ~np.isnan(P[:, 0]); n = len(P); out = []

    def dev(t, ok):
        if not ok[t]: return 0
        a, b = max(0, t - 7), t + 8; q = track(np.c_[ok[a:b], P[a:b]], ok[a:b], t - a)
        return 0 if q is None else max(np.hypot(*(P[t] - q)[:2]), np.hypot(*(P[t] - q)[2:])) / max(np.hypot(*(q[2:] - q[:2])), 1)
    d = np.array([dev(t, ok) for t in range(n)])
    while len(out) < most * n and d.max() > thr:
        t = int(d.argmax()); lo, hi = max(0, t - 6), min(n, t + 7); best = [t]
        for k in (1, 2, 3):
            C = []
            for a in range(max(0, t - 3), min(n - k, t + 3) + 1):
                if not ok[a:a + k].all(): continue
                o = ok.copy(); o[a:a + k] = False
                if max(dev(j, o) for j in range(lo, hi)) <= thr: C.append((conf[a:a + k].mean(), a))
            if C: a = min(C)[1]; best = list(range(a, a + k)); break
        ok[best] = False; P[best] = np.nan; out += best
        for j in range(max(0, best[0] - 6), min(n, best[-1] + 7)): d[j] = dev(j, ok)
    return P, sorted(out)


if __name__ == "__main__":
    os.chdir(D + "/../.."); TH = [float(x) / 100 for x in sys.argv[1:]] or [.08, .10, .15]
    G = {int(f[-10:-4]): np.array([float(open(f).read().split()[j]) for j in (5, 6, 8, 9)]) * [1920, 1080, 1920, 1080] for f in glob.glob("data/extra_L005*/labels/val/*.txt")}; G = {k: g for k, g in G.items() if 560 <= k <= 1860}
    err = lambda p, g: np.inf if np.isnan(p[0]) else 100 * max(np.hypot(*(p - g)[:2]), np.hypot(*(p - g)[2:])) / np.hypot(*(g[2:] - g[:2]))
    M = collections.defaultdict(lambda: np.full((1301, 4), np.nan)); Z = collections.defaultdict(lambda: np.zeros(1301))
    for f in glob.glob("report/L005rec/deepx/*.csv") + ["report/cap/ev/deep/L005_2.csv"]:
        for r in csv.DictReader(open(f)):
            i = int(r["frame"]) - 560
            if r["stride"] == "1" and 0 <= i < 1301:
                P = M[r["model"]]
                if r["p1x"] and float(r["conf"]) >= .25: P[i] = [float(r[c]) for c in ("p1x", "p1y", "p2x", "p2y")]; Z[r["model"]][i] = float(r["conf"])
    for z, m in (("hb", "hb_s3"), ("v12", "v1.2")):          # 筆電跑的整支推論
        for r in csv.DictReader(open(f"report/curve_cmp/pred_{z}.csv")):
            i = int(r["frame"]) - 560
            if 0 <= i < 1301 and r["p1x"] and float(r["conf"]) >= .25: M[m + "筆電e0"][i] = [float(r[c]) for c in ("p1x", "p1y", "p2x", "p2y")]; Z[m + "筆電e0"][i] = float(r["conf"])
    last = {}                                                # 每組只留最後一個權重
    for m in M: k, e = m.rsplit("e", 1); last[k] = max(last.get(k, 0), int(e))
    keep = {"hb_s3筆電e0": "hb_s3 筆電", "v1.2筆電e0": "v1.2 筆電", "v2e86": "v1.2", "o2e98": "v1.2.5"}; ks = sorted(G); tot = collections.Counter(); print(f"標註 {len(ks)} 張；每格：畫錯 >10% 張數（丟掉幾幀）；括號外第一個是只補漏抓")
    for m in sorted(M):
        k, e = m.rsplit("e", 1)
        if m not in keep and (int(e) != last[k] or not re.fullmatch(r"(hb|hc|hf|hg|lg|lz|xnet|xgrs|v1\.2|v1\.2\.5|v17|r6[a-d]|r2[A-Z]+|vz|ng)_s\d+", k)): continue
        P = M[m]; b = np.array([err(curve(P)[0][x - 560], G[x]) for x in ks]); row = [f"{int(np.isnan(P[:, 0]).sum()):4d} 漏", f"{(b > 10).sum():3d}"]; tot["前"] += (b > 10).sum(); tot["n"] += len(ks)
        for th in TH:
            Q, o = reject(P, Z[m], th); a = np.array([err(curve(Q)[0][x - 560], G[x]) for x in ks]); s, w = ((b > 10) & (a <= 10)).sum(), ((b <= 10) & (a > 10)).sum(); row.append(f"{th:.0%}: {(a > 10).sum():3d}（丟 {len(o)}，救 {s}，弄壞 {w}）"); tot[th] += (a > 10).sum(); tot[th, "救"] += s; tot[th, "壞"] += w
        print(f"{keep.get(m, m):14s}", "  ".join(row), flush=True)
    print(dict(tot))

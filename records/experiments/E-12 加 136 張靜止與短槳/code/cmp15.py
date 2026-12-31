"""v15（n）對 v1.2 所屬的 v13（o）：各 14 個權重。漏抓、>4%、p95；影片段落用逐幀輸出。"""
import glob, os, re
import numpy as np, pandas as pd
R = "report/v15/ev15"
def load(d):
    L = []
    for f in glob.glob(f"{R}/{d}/*_val.csv"):
        x = pd.read_csv(f); x["m"] = os.path.basename(f)[:-8]; L.append(x)
    x = pd.concat(L); x["e"] = x[["e1", "e2"]].max(axis=1) * 100; x["v"] = x.m.str[0]; return x
V = load("val"); V["g"] = V.stem.map(lambda s: "T001" if s.startswith("T001") else "H01" if s.lower().startswith("h01") else "hard" if "hard" in s else s.split("_")[0]); D = {"v13 val": V}
print(V.drop_duplicates("stem").g.value_counts().to_dict())
def row(n, x, st=1):
    x = x[x.stride == st]; k = x.groupby(["v", "m"]).apply(lambda t: pd.Series(dict(miss=t.miss.mean() * 100, g4=(t.e[t.miss == 0] > 4).mean() * 100, med=t.e.median(), p95=t.e.quantile(.95))), include_groups=False)
    f = lambda v, c: f"{k.loc[v][c].median():6.2f} [{k.loc[v][c].min():.1f},{k.loc[v][c].max():.1f}]"
    print(f"{n:16s} n={x.stem.nunique():3d} " + " | ".join(f"{c} 舊{f('o', c)} 新{f('n', c)}" for c in ("miss", "g4", "p95")))
row("全部", V); [row(g, V[V.g == g]) for g in V.g.unique()]
for d in ("b06", "L005", "L051"): row(d, load(d))
row("三幀相同 全部", V, 0); row("三幀相同 T001", V[V.g == "T001"], 0); row("三幀相同 H01", V[V.g == "H01"], 0); [row("三幀相同 " + d, load(d), 0) for d in ("b06", "L005", "L051")]
print("== 逐幀影片（漏抓 = 信心 <0.25；長度 = 槳長 ÷ 該片段所有模型 p90）")
for v in ("L005", "L051", "L030_start", "L018_start", "L052_start"):
    x = pd.concat([pd.read_csv(f"{R}/deep/{v}_{s}.csv") for s in (2, 3)]); x["v"] = x.model.str[0]; x["miss"] = x.conf < .25; x["L"] = np.hypot(x.p1x - x.p2x, x.p1y - x.p2y); x["L"] /= x.L[~x.miss].quantile(.9)
    k = x.groupby(["v", "model"]).miss.mean() * 100; q = x[~x.miss].groupby(["v", "frame"]).L.median().unstack(0)
    print(f"{v:11s} 幀 {x.frame.nunique()} 漏抓% 舊 {k['o'].median():.1f} [{k['o'].min():.1f},{k['o'].max():.1f}] 新 {k['n'].median():.1f} [{k['n'].min():.1f},{k['n'].max():.1f}]")

"""v15 是否真的退步：每張圖取各 seed 7 權重的中位誤差，新減舊；區間以「同影片連續段」為單位 bootstrap。"""
import glob, os, re
import numpy as np, pandas as pd
R = "report/v15/ev15"; L = []
for d in ("val", "b06", "L005", "L051"):
    for f in glob.glob(f"{R}/{d}/*_val.csv"): x = pd.read_csv(f).query("stride==1"); b = os.path.basename(f); x["v"], x["s"], x["set"] = b[0], b[1], d; L.append(x)
X = pd.concat(L); X["e1"] *= 100; X["e2"] *= 100; X["e"] = X[["e1", "e2"]].max(axis=1); X.loc[X.miss == 1, ["e", "e1", "e2"]] = np.nan
def grp(r): s = r.stem; return r["set"] if r["set"] != "val" else "T001" if s.startswith("T001") else "H01" if s.lower().startswith("h01") else "hard" if "hard" in s else re.sub(r"_?\d+$", "", s)[:18]
U = X.drop_duplicates("stem")[["stem", "set"]].copy(); U["g"] = U.apply(grp, axis=1); U["no"] = U.stem.str.extract(r"(\d+)$").astype(float); U["pre"] = U.stem.str.replace(r"_?\d+$", "", regex=True); U = U.sort_values(["pre", "no"]); U["seg"] = ((U.no.diff().abs() > 15) | (U.pre != U.pre.shift())).cumsum(); U["seg"] = U.seg * 100 + U.groupby("seg").cumcount() // 10
P = X.groupby(["stem", "v", "s"])[["e", "e1", "e2"]].median().unstack(["v", "s"]); r = np.random.default_rng(0); D = U.set_index("stem")
for s in "23":
    for c in ("e", "e1", "e2"): D[f"{c}{s}"] = P[c]["n"][s] - P[c]["o"][s]
D["o"], D["n"] = P["e"]["o"].mean(axis=1), P["e"]["n"].mean(axis=1)
def ci(t, f): G = [q for _, q in t.groupby("seg")]; B = [f(pd.concat([G[i] for i in r.integers(0, len(G), len(G))])) for _ in range(400)]; return "%+.2f [%+.2f,%+.2f]" % (f(t), *np.nanpercentile(B, [2.5, 97.5]))
print("組 張 段 | 平均差 [95%] | seed2 seed3 | p1差 p2差 | >4% 舊 新 | >3% 差")
for g, t in [("全部val", D[D.set == "val"]), *D.groupby("g")]:
    print(f"{g:18s} {len(t):3d} {t.seg.nunique():3d} |", ci(t, lambda q: (q.n - q.o).mean()), "| %+.2f %+.2f | %+.2f %+.2f | %d %d" % (t.e2.mean() if False else t["e2"].mean(), t["e3"].mean(), t[["e12", "e13"]].mean().mean(), t[["e22", "e23"]].mean().mean(), (t.o > 4).sum(), (t.n > 4).sum()), "|", (t.n > 3).sum() - (t.o > 3).sum())
B = D[(D[["e2", "e3"]].min(axis=1) > 1)].assign(d=D.n - D.o).sort_values("d", ascending=False); print("兩個 seed 都變差 >1% 的圖", len(B), "；都變好 >1%", (D[["e2", "e3"]].max(axis=1) < -1).sum()); print(B[["g", "o", "n", "e2", "e3"]].head(15).round(2))
Bt = D[(D[["e2", "e3"]].max(axis=1) < -1)]; print(Bt.g.value_counts().to_dict())
D.to_csv("report/v15/regress.csv")

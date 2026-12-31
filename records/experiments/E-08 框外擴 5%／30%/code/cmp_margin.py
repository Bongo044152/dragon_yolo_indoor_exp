"""框外擴 5%／30% 對 15%（v13 批）：同 seed 各 7 個權重（epoch 86~98）。用法: python cmp_margin.py 評估資料夾..."""
import glob, os, sys
import numpy as np, pandas as pd
L = []
for d in ["report/v15/ev15/val", *sys.argv[1:]]:
    for f in glob.glob(f"{d}/*_val.csv"):
        b = os.path.basename(f)[:-8]
        if d.endswith("ev15/val") and b[0] != "o": continue
        x = pd.read_csv(f); m, r = ("m15", b[1:]) if b[0] == "o" else b.split("_s"); x["m"], x["s"], x["ep"] = m, int(r[0]), int(r[2:]); L.append(x)
V = pd.concat(L); V = V[V.stride == 1]; V["e"] = V[["e1", "e2"]].max(axis=1) * 100
V["g"] = V.stem.map(lambda s: "T001" if s.startswith("T001") else "H01" if s.lower().startswith("h01") else "其他"); print(V.groupby(["m", "s"]).ep.nunique().to_dict())
for g in ("全部", "T001", "H01"):
    x = V if g == "全部" else V[V.g == g]; print("==", g, x.stem.nunique())
    k = x.groupby(["m", "s", "ep"]).apply(lambda t: pd.Series({"漏抓": t.miss.mean() * 100, ">4%": (t.e[t.miss == 0] > 4).mean() * 100, "中位": t.e[t.miss == 0].median(), "p95": t.e[t.miss == 0].quantile(.95)}), include_groups=False)
    for (m, s), q in k.groupby(level=[0, 1]): print(m, "seed", s, " ".join(f"{c} {q[c].median():.2f} [{q[c].min():.2f},{q[c].max():.2f}]" for c in q))

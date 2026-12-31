"""第 0 步結算。判準（考試前就訂好）：
  兩間房的模型，換新背景的失敗率比「貼回原背景」高 10 個百分點以上，而且六間房的模型增加得比較少 → 背景真的會騙到模型，值得練換背景。
用法: python result_room.py 結果.csv..."""
import csv
import sys

import numpy as np

R = [r for f in sys.argv[1:] for r in csv.DictReader(open(f))]
MODEL = list(dict.fromkeys(r["model"] for r in R))
KIND = {"原圖": ("o",), "貼回原背景": ("p",), "新背景": ("a", "a2", "b", "d", "d2"), "室內": ("a", "a2"), "戶外": ("b",), "暗": ("d", "d2")}


def rows(m, k):
    return [r for r in R if r["model"] == m and r["kind"] in KIND[k]]


def rate(m, k):
    return 100 * np.mean([int(r["fail"]) for r in rows(m, k)])


print("失敗率 %（漏抓或 >10% 槳長）；括號是漏抓")
print("模型      " + "".join(f"{k:>14}" for k in KIND))
for m in MODEL:
    print(f"{m:10}" + "".join(f"{rate(m, k):8.1f}({100 * np.mean([r['err'] == '' for r in rows(m, k)]):4.1f})" for k in KIND))
print("\n抓到時的誤差中位 / p95（% 槳長）")
for m in MODEL:
    print(f"{m:10}" + "".join("  {:4.1f}/{:5.1f}".format(*np.percentile([float(r["err"]) for r in rows(m, k) if r["err"]] or [np.nan], [50, 95])) for k in KIND))

# 差值與信賴區間：以「同一張原圖」為單位重抽（同一張的五個背景綁在一起）
rng = np.random.default_rng(0)
key = sorted({(r["vid"], r["t"]) for r in R})


def gain(ms):
    M = np.zeros((len(key), 2))
    for i, k in enumerate(key):
        for j, z in enumerate(("貼回原背景", "新背景")):
            M[i, j] = np.mean([int(r["fail"]) for m in ms for r in T[m, z, k]])
    d = 100 * (M[:, 1] - M[:, 0])
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return d.mean(), *np.percentile(b, [2.5, 97.5])


T = {(m, z, k): [] for m in MODEL for z in ("貼回原背景", "新背景") for k in key}
for r in R:
    for z in ("貼回原背景", "新背景"):
        if r["kind"] in KIND[z]:
            T[r["model"], z, (r["vid"], r["t"])].append(r)
two, six = [m for m in MODEL if m.startswith("r2")], [m for m in MODEL if m.startswith("r6")]
g2, g6 = gain(two), gain(six)
print("\n換背景讓失敗率增加（百分點，95% 區間）")
print("兩間房 %.1f [%.1f, %.1f]" % g2, "｜每個模型", [round(gain([m])[0], 1) for m in two])
print("六間房 %.1f [%.1f, %.1f]" % g6, "｜每個模型", [round(gain([m])[0], 1) for m in six])
for m in MODEL:
    if m not in two + six:
        print(m, "%.1f [%.1f, %.1f]" % gain([m]))
print("判定：", "過關" if g2[0] >= 10 and g6[0] < g2[0] else "不過關")

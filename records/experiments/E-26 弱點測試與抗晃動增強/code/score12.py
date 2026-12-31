"""v1.2 底的泛化實驗計分（2026-12-24，看到新模型成績之前寫好）。
沒練過的五組考題：T001、H01、教室 B06、L005 回槳、靜止片頭。失敗 = 漏抓或誤差 >10% 槳長，每組先取 7 個權重平均。
主指標 = 五組失敗率的簡單平均（每組一樣重）；判準 = 同種子比 v0（原本的 v1.2）低，每個種子都要。
用法: python score12.py v0 vk vz vkz"""
import collections, csv, glob, os, re, subprocess, sys
import numpy as np
os.chdir(os.path.dirname(os.path.abspath(__file__)) + "/../.."); sys.path.insert(0, "analysis/metric"); V = sys.argv[1:]
for n in {os.path.basename(d) for d in glob.glob("report/shake/v*_s*")}:
    f = f"report/shake/{n}/L005_{n}.csv"
    if os.path.exists(f): subprocess.run(["cp", f, "report/L005rec/deepx/"]); subprocess.run(["cp", f"report/shake/{n}/exam_{n}.csv", "report/exam/pred/"])
import exam_val as X
G = collections.defaultdict(dict)
for p in glob.glob("report/shake/v*_s*/v*_s*e*.csv"):
    v, s = re.fullmatch(r"(.+)_s(\d+)e\d+\.csv", os.path.basename(p)).groups(); g = collections.defaultdict(list)
    for r in csv.DictReader(open(p)): g[re.sub(r"_\d+$", "", r["stem"])].append(r["miss"] == "1" or 100 * max(float(r["e1"]), float(r["e2"])) > 10)
    for k in ("T001", "H01", "B06"): G[v, s].setdefault(k, []).append(100 * np.mean(g[k]))
st = [n for n in X.T if X.grp(n) == "靜止片頭"]
for (v, s), S in X.E.items():
    if (v, s) in G: G[v, s]["靜止片頭"] = [100 * np.mean([a or b > 10 for n in st for a, b in S[n]])]
for l in subprocess.run([sys.executable, "-W", "ignore", "analysis/metric/l005_full.py"], capture_output=True, text=True).stdout.splitlines():
    c = [x.strip() for x in l.split("|")]
    if len(c) > 4 and (c[1], c[2]) in G: G[c[1], c[2]]["L005 回槳"] = [float(c[3])]
W = collections.defaultdict(lambda: collections.defaultdict(list))
for f in glob.glob("report/shake/v*_s*/weak*.csv"):
    for r in csv.DictReader(open(f)): W[tuple(r["model"].rsplit("_s", 1))][r["kind"]].append(int(r["fail"]))
K = ["T001", "H01", "B06", "L005 回槳", "靜止片頭"]; Q = ["三幀相同", "暗＋雜訊 8", "晃 1px", "晃 2px", "晃 4px"]
print("| 版本 | 種子 | " + " | ".join(K) + " | 平均 | 比 v0 | " + " | ".join(Q) + " |\n" + "|---" * (len(K) + len(Q) + 4) + "|")
avg = lambda k: np.mean([np.mean(G[k][g]) for g in K]) if k in G and all(g in G[k] for g in K) else np.nan
for v in V:
    for k in sorted(z for z in G if z[0] == v): print(f"| {v} | {k[1]} | " + " | ".join(f"{np.mean(G[k][g]):.1f}" if g in G[k] else "-" for g in K) + f" | {avg(k):.1f} | {avg(k) - avg((V[0], k[1])):+.1f} | " + " | ".join(f"{100 * np.mean(W[k][q]):.0f}" if W[k][q] else "-" for q in Q) + " |")

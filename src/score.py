"""702 張考題與 L027 片頭的成績。用法: python tools/run.py score 名稱 ... [--groups] [--fails]

名稱對應 results/val_<名稱>.csv 與 L027_<名稱>.csv。預設只印每個權重一行；--groups 逐組，--fails 列出失敗的圖。"""
import argparse
import csv
import os
import sys

import numpy as np

import metrics as M


def evaluate(path, gt, ref):
    """回傳 {模型: {stem: (組, 誤差, 超出容忍, 角度)}}，漏抓的誤差是 inf。"""
    out = {}
    for r in csv.DictReader(open(path, encoding="utf-8")):
        g = M.group(r["stem"])
        if not g:
            continue
        q = gt[r["set"], r["stem"]]
        if r["x1"]:
            p = M.points(r)
            v = g, M.error(p, q), M.excess(p, q, ref[M.video(r["stem"])]), M.angle(p, q)
        else:
            v = g, np.inf, 0, 0
        out.setdefault(r["model"], {})[r["set"], r["stem"]] = v
    for m, rows in out.items():
        n = {g: sum(v[0] == g for v in rows.values()) for g in M.GROUPS}
        if n != M.GROUPS:
            sys.exit(f"{m} 的考題張數不對：{n}")
    return out


def summary(rows):
    e = np.array([v[1] for v in rows.values()])
    miss, wrong = int(np.isinf(e).sum()), int((np.isfinite(e) & (e > 10)).sum())
    total = sum(w * np.mean([min(v[1], 100) for v in rows.values() if v[0] == g]) for g, w in M.WEIGHT.items())
    return {"失敗": miss + wrong, "漏抓": miss, "畫錯": wrong, "超出容忍": sum(v[2] > 0 for v in rows.values()), "角度>3°": sum(v[3] > 3 for v in rows.values()),
            "中位%": f"{np.median(e):.2f}", "p95%": f"{np.percentile(e, 95, method='lower'):.1f}", "總分": f"{total:.2f}"}


def l027(path):
    n = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path, encoding="utf-8")):
            n[r["model"]] = n.get(r["model"], 0) + (float(r["conf"]) < .25)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--groups", action="store_true")
    ap.add_argument("--fails", action="store_true")
    a = ap.parse_args()
    data = os.environ["DB_DATA"]
    gt, ref = M.load_labels(f"{data}/exam/labels.csv")
    head = None
    for name in a.names:
        path = f"{data}/results/val_{name}.csv"
        if not os.path.exists(path):
            sys.exit(f"沒有 results/val_{name}.csv；先跑 python tools/run.py exam {name}")
        clip = l027(f"{data}/results/L027_{name}.csv")
        for m, rows in evaluate(path, gt, ref).items():
            s = {**summary(rows), "L027漏抓": clip.get(m, "—")}
            if head is None:
                head = list(s)
                print("模型 | " + " | ".join(head))
            print(f"{m} | " + " | ".join(str(s[k]) for k in head))
            if a.groups:
                for g, n in M.GROUPS.items():
                    x = np.array([v[1] for v in rows.values() if v[0] == g])
                    print(f"    {g}（{n}）漏抓 {int(np.isinf(x).sum())}、畫錯 {int((np.isfinite(x) & (x > 10)).sum())}、中位 {np.median(x):.2f}")
            if a.fails:
                print("    失敗：" + "、".join(f"{k[1]} {'漏抓' if np.isinf(v[1]) else f'{v[1]:.0f}%'}" for k, v in rows.items() if v[1] > 10))

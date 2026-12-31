"""各後處理組合對 val 標註的誤差與全片段抖動。用法: evaluate.py（在本資料夾的 raw/ 上跑）。"""
from pathlib import Path

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from postproc import ALL_STEPS, process, runs

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1] / "runpod_backup/pts_v9"
check = pd.read_csv(HERE / "index_check.csv")
assert (check.best_offset == 0).all()
meta = pd.read_csv(LAB / "val_eval6/meta.csv").set_index("stem").subset.to_dict()
OFFSET = {"B18": 0, "C03": 7, "T001": 1}
gt, size = [], {}
for _, r in check.iterrows():
    vid = r.stem.split("_")[0]
    f = LAB / ("b06_val" if vid == "B06" else "val_eval6") / f"{r.stem}.pts.txt"
    pts = {int(a): (float(x) * r.w, float(y) * r.h) for a, x, y in (l.split() for l in f.read_text().split("\n") if l.strip())}
    gt.append((vid, int(r.stem.rsplit("_", 1)[1]) + OFFSET.get(vid, -1), meta.get(r.stem, "b06"), *pts[0], *pts[1]))
    size[vid] = r.w
size["X01"] = 1920
gt = pd.DataFrame(gt, columns=["vid", "frame", "subset", "g1x", "g1y", "g2x", "g2y"])


def without(k):
    return tuple(s for s in ALL_STEPS if s != k)


VARIANTS = {"原始": ((), "geom")}
for i, s in enumerate(ALL_STEPS):
    VARIANTS[f"累加 +{s}"] = (ALL_STEPS[:i + 1], "geom")
for s in ALL_STEPS:
    VARIANTS[f"移除 -{s}"] = (without(s), "geom")
for s in ALL_STEPS:
    VARIANTS[f"單獨 {s}"] = ((s,), "geom")
VARIANTS["單獨 sg11(xy)"] = (("sg11",), "xy")
VARIANTS["全流程 sg11(xy)"] = (ALL_STEPS, "xy")


def run_variant(model, steps, main):
    """回傳 (標註幀誤差表, 每部影片的後處理座標)。"""
    errs, tracks = [], {}
    for vid in sorted(size):
        df = pd.read_csv(HERE / f"raw/{model}_{vid}.csv")
        p1, p2, flags, events = process(df, size[vid], steps, main)
        tracks[vid] = (df.frame.to_numpy(), p1, p2, flags, events)
        g = gt[gt.vid == vid]
        pos = pd.Series(range(len(df)), index=df.frame)[g.frame].to_numpy()
        G1, G2 = g[["g1x", "g1y"]].to_numpy(), g[["g2x", "g2y"]].to_numpy()
        L = np.linalg.norm(G2 - G1, axis=1)
        errs.append(pd.DataFrame({
            "vid": vid, "frame": g.frame.to_numpy(), "subset": g.subset.to_numpy(),
            "raw_det": df.detected.to_numpy()[pos] == 1,
            "e1": 100 * np.linalg.norm(p1[pos] - G1, axis=1) / L,
            "e2": 100 * np.linalg.norm(p2[pos] - G2, axis=1) / L,
            "changed_by": [",".join(k for k, v in flags.items() if v[i]) for i in pos]}))
    return pd.concat(errs, ignore_index=True), tracks


def second_diff(p):
    out = [np.linalg.norm(np.diff(p[a:b], 2, axis=0), axis=1) for a, b in runs(~np.isnan(p[:, 0])) if b - a > 2]
    return np.concatenate(out)


def jitter(tracks, vids, width_norm=True):
    """二階差分，換算到 1920 寬的像素；片段之間不跨接。"""
    res = []
    for k in (1, 2):
        d = []
        for v in vids:
            frames = tracks[v][0]
            cut = np.flatnonzero(np.diff(frames) != 1) + 1
            for part in np.split(tracks[v][k], cut):
                d.append(second_diff(part) * 1920 / size[v])
        d = np.concatenate(d)
        res += [np.median(d), np.percentile(d, 95)]
    return res


def stats(e, col):
    x = e[col].to_numpy()
    return {"mean": x.mean(), "med": np.median(x), "p95": np.percentile(x, 95), "max": x.max(),
            ">5": int((x > 5).sum()), ">10": int((x > 10).sum())}


def main():
    val_vids = sorted(set(gt.vid))
    for model in ("v07", "v09"):
        rows, per_frame, base = [], [], None
        for name, (steps, mainf) in VARIANTS.items():
            e, tr = run_variant(model, steps, mainf)
            if base is None:
                base = e
            c = e[base.raw_det]  # 所有組合用同一批幀（原始有偵測到的標註幀）
            row = {"variant": name, "n": len(c)}
            for col, p in (("e1", "p1"), ("e2", "p2")):
                row.update({f"{p}_{k}": v for k, v in stats(c, col).items()})
                d = c[col] - base[base.raw_det][col]
                row[f"{p}_better"], row[f"{p}_worse"] = int((d < -1).sum()), int((d > 1).sum())
            row["filled_labeled"] = int((~base.raw_det & e.e1.notna()).sum())
            row.update(dict(zip(("j1_med", "j1_p95", "j2_med", "j2_p95"), jitter(tr, val_vids))))
            row.update(dict(zip(("x01_j1_med", "x01_j1_p95", "x01_j2_med", "x01_j2_p95"), jitter(tr, ["X01"]))))
            for sub, g in c.groupby("subset"):
                row[f"{sub}_p1_mean"], row[f"{sub}_p2_mean"] = g.e1.mean(), g.e2.mean()
            rows.append(row)
            per_frame.append(e.assign(variant=name))
        t = pd.DataFrame(rows)
        t.round(3).to_csv(HERE / f"metrics_{model}.csv", index=False)
        pd.concat(per_frame).round(3).to_csv(HERE / f"per_frame_{model}.csv", index=False)
        print(f"==== {model}: 標註幀 {len(base)}, 原始漏抓 {int((~base.raw_det).sum())}, 比較用 {int(base.raw_det.sum())}")
        show = ["variant"] + [f"{p}_{k}" for p in ("p1", "p2") for k in ("mean", "med", "p95", "max", ">5", ">10")]
        print(t[show].round(2).to_string(index=False))
        print(t[["variant", "p1_better", "p1_worse", "p2_better", "p2_worse", "filled_labeled", "j1_med", "j2_med",
                 "j1_p95", "j2_p95", "x01_j1_med", "x01_j2_med"]].round(2).to_string(index=False))
        sub = t[t.variant.isin(["原始", "累加 +sg7", "累加 +hermite"])]
        print(sub[["variant"] + [c for c in t.columns if c.endswith("_mean") and c[:2] not in ("p1", "p2")]].round(2).T.to_string())

    # 標註本身的二階差分（連續標註幀），同一批幀與預測比較
    for model in ("v07", "v09"):
        _, raw = run_variant(model, (), "geom")
        _, full = run_variant(model, ALL_STEPS, "geom")
        out = {"標註": [[], []], "原始": [[], []], "全流程": [[], []]}
        for vid, g in gt.groupby("vid"):
            g = g.sort_values("frame")
            fr = g.frame.to_numpy()
            for a, b in zip(np.r_[0, np.flatnonzero(np.diff(fr) != 1) + 1], np.r_[np.flatnonzero(np.diff(fr) != 1) + 1, len(fr)]):
                if b - a < 3:
                    continue
                pos = pd.Series(range(len(raw[vid][0])), index=raw[vid][0])[fr[a:b]].to_numpy()
                for k, cols in enumerate((["g1x", "g1y"], ["g2x", "g2y"])):
                    for name, arr in (("標註", g[cols].to_numpy()[a:b]), ("原始", raw[vid][k + 1][pos]), ("全流程", full[vid][k + 1][pos])):
                        out[name][k].append(np.linalg.norm(np.diff(arr, 2, axis=0), axis=1) * 1920 / size[vid])
        print(model, "連續標註段二階差分中位 (p1, p2)：",
              {n: [round(float(np.nanmedian(np.concatenate(v[k]))), 2) for k in (0, 1)] for n, v in out.items()},
              "點數", len(np.concatenate(out["標註"][0])))


if __name__ == "__main__":
    main()

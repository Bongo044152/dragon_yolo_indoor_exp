"""L005 回槳失敗：錯在哪一端、沿槳還是垂直，並出放大疊圖（綠=標註，紅=hb_s3，黃=cs_s3；圓=p2，方=p1）。"""
import csv, collections, glob, cv2, numpy as np
W = np.array([1920, 1080] * 2); G = {r["stem"]: np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W for r in csv.DictReader(open("report/val_full/labels_706.csv")) if r["stem"].startswith("L005") and not r["stem"].startswith("L005_0000")}
P = collections.defaultdict(dict)
for f in ("val_hb2", "val_ft", "val_cs_s2", "val_cs_s3"):
    for r in csv.DictReader(open(f"report/finetune/{f}.csv")):
        if r["x1"] and r["stem"] in G: P[r["model"]][r["stem"]] = np.array([float(r[k]) for k in ("x1", "y1", "x2", "y2")]) * W
L = {s: np.hypot(*(g[2:] - g[:2])) for s, g in G.items()}; full = np.percentile(list(L.values()), 90); M = ["hb_s2", "hb_s3", "cs_s2e9", "cs_s3e9"]; bad = set()
for s, g in sorted(G.items()):
    u = (g[2:] - g[:2]) / L[s]; n = np.array([-u[1], u[0]]); o = []
    for m in M:
        if s not in P[m]: o.append(f"{m} 漏抓"); bad.add(s); continue
        d = (P[m][s] - g) * 100 / L[s]; a, b = d[:2], d[2:]
        if max(np.hypot(*a), np.hypot(*b)) > 10: bad.add(s); o.append(f"{m} 握把 往內{a@u:+.0f} 垂直{abs(a@n):.0f}；槳尖 往外{b@u:+.0f} 垂直{abs(b@n):.0f}")
    if o: print(s, "槳長 %.0f px（全長的 %.0f%%）" % (L[s], 100 * L[s] / full), " | ".join(o))
T = []
for s in sorted(bad):
    im = cv2.imread(glob.glob(f"data/ft_short/exampack/val960/*__{s}.webp")[0])[..., 1]; h, w = im.shape; S = np.array([w, h] * 2) / W; g = G[s] * S; c = (g[:2] + g[2:]) / 2; r = int(max(70, .75 * L[s] * S[0])); r = min(r, h // 2 - 1); x0, y0 = int(np.clip(c[0] - r, 0, w - 2 * r)), int(np.clip(c[1] - r, 0, h - 2 * r))
    z = cv2.cvtColor(cv2.resize(im[y0:y0 + 2 * r, x0:x0 + 2 * r], (400, 400), interpolation=cv2.INTER_CUBIC), cv2.COLOR_GRAY2BGR); k = z.copy()
    for q, col in [(g, (0, 255, 0))] + [(P[m][s] * S, col) for m, col in (("hb_s3", (0, 0, 255)), ("cs_s3e9", (0, 255, 255))) if s in P[m]]:
        q = (q - [x0, y0] * 2) * 200 / r; a, b = tuple(int(v) for v in q[:2]), tuple(int(v) for v in q[2:]); cv2.rectangle(k, (a[0] - 6, a[1] - 6), (a[0] + 6, a[1] + 6), col, 2); cv2.circle(k, b, 7, col, 2, cv2.LINE_AA)
    cv2.putText(k, s, (6, 22), 0, .65, (255, 255, 0), 2); T.append(np.vstack([z, k]))
print(len(bad)); T += [np.zeros_like(T[0])] * (-len(T) % 5); cv2.imwrite("report/finetune/recover_err.jpg", np.vstack([np.hstack(T[i:i + 5]) for i in range(0, len(T), 5)]), [1, 90])
